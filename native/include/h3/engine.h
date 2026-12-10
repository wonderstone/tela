// The H3 engine's C API: raw inputs in, frames and sound out. The CLI (apps/h3) and any server call these functions.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#  ifdef H3_BUILDING_SHARED
#    define H3_API __declspec(dllexport)
#  else
#    define H3_API __declspec(dllimport)
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define H3_API __attribute__((visibility("default")))
#  else
#    define H3_API
#  endif
#endif

#define H3_VERSION "0.3.0"
#define H3_ABI_VERSION 3u

typedef struct h3_engine h3_engine;

// One reference picture (<Picture 1..N>), RGB24 [height, width].
typedef struct h3_picture {
  const uint8_t* rgb;
  int width, height;
  double megapixels;  // 0 = default (output pixel area or sheet_megapixels)
} h3_picture;

// One render's raw inputs, decoded by the caller (the CLI decodes mp4/png/wav). Preparing them (drawing the guide,
// building the sheet) is the caller's job, not the engine's.
typedef struct {
  const uint8_t* guide;  // RGB24 [guide_frames, guide_height, guide_width]
  int guide_frames, guide_width, guide_height;
  float guide_fps;
  const uint8_t* sheet;  // RGB24 [sheet_height, sheet_width]: the character sheet (1-sheet fallback when sheet_count == 0)
  int sheet_width, sheet_height;
  const char* prompt;    // UTF-8
  const float* audio;    // PCM [audio_samples, audio_channels], the clip's sound (forced audio); NULL = no forced audio
  int audio_samples, audio_rate, audio_channels;
  int width, height, frames;  // output size; 0 = from the guide at the `megapixels` option, all guide frames
  uint64_t seed;
  const char* request;   // a captured DiT request (request.safetensors) replacing encode + pack; NULL = from the raw inputs
  const struct h3_picture* sheets;  // optional multi-picture list (<Picture 1..N>); sheet_count == 0 uses sheet/sheet_width/sheet_height
  int sheet_count;
  const char* prompt_neg;  // optional negative prompt for CFG (NULL = none)
  float cfg_scale;         // <= 1.0 disables CFG (default 0)
  // Orthogonal latent hard conditioning (optional, NULL/0 = omitted):
  const uint8_t* first_frame;  // RGB24 [first_frame_height, first_frame_width], anchored at frame 0 (stretch)
  int first_frame_width, first_frame_height;
  const uint8_t* last_frame;   // RGB24 [last_frame_height, last_frame_width], anchored at frames-1 (center cover-crop)
  int last_frame_width, last_frame_height;
  const uint8_t* cond_video;   // RGB24 [cond_frames, cond_height, cond_width], clip anchored at cond_frame_idx (center crop)
  int cond_frames, cond_width, cond_height;
  float cond_fps;              // must be 24.f (or <= 0 defaults to 24.f)
  int cond_frame_idx;          // target pixel frame index (default 0; <0 counts from end of output frames)
  const float* cond_audio;     // PCM [cond_audio_samples, cond_audio_channels], drives Kind::cond_audio at target timeline
  int cond_audio_samples, cond_audio_rate, cond_audio_channels;
} h3_inputs;

// Engine-owned until the next h3_render or h3_close.
typedef struct {
  const uint8_t* frames;  // RGB24 [frame_count, height, width]
  int frame_count, width, height;
  const float* audio;     // PCM [audio_samples, 2]
  int audio_samples, audio_rate;
  const float* latent;    // the final video latent [24, t, h/16, w/16], host
  size_t latent_floats;
  int is_cache_hit;       // encode was skipped: the same encoder inputs, size and encoders as an earlier render
  double encode_ms, pack_ms, sample_ms, decode_ms, restore_ms;
  const double* step_ms;  // [steps]
  int steps;
  size_t peak_bytes;
} h3_outputs;

// Live render stage events delivered to h3_set_progress() when registered.
typedef enum h3_stage {
  H3_STAGE_ENCODE_START = 0,
  H3_STAGE_ENCODE_DONE = 1,
  H3_STAGE_SAMPLE_START = 2,
  H3_STAGE_BLOCK = 3,
  H3_STAGE_STEP_X0 = 4,
  H3_STAGE_DECODE_START = 5,
  H3_STAGE_DECODE_DONE = 6,
  H3_STAGE_DONE = 7,
  H3_STAGE_CALIBRATE = 8
} h3_stage;

// Snapshot passed to the optional progress callback (valid only for the duration of the call).
typedef struct h3_progress_event {
  h3_stage stage;
  int step, steps;                 // 0-based step index and total steps
  int block, blocks;               // 1-based completed blocks (H3_STAGE_BLOCK) and total blocks
  int frames, width, height;       // output frames and pixels
  int video_t, video_h, video_w;   // latent grid dimensions
  int packed_rows;                 // active DiT sequence rows M (for live TOPS)
  int resident_blocks, total_blocks;
  int is_spark;
  float spark_topk;
  int cc;                          // GPU compute capability (e.g. 89, 86)
  const char* gpu_name;
  const char* quant;               // "W4A4", "W4A8", "W8A8", or "BF16"
  size_t vram_budget;              // active VRAM ceiling in bytes (0 = auto / full card)
  size_t stream_bytes;             // streamed weight bytes per step when resident_blocks < total_blocks
  double stage_ms;                 // elapsed ms for the completed stage / step
  double encode_ms, dit_ms, decode_ms;  // < 0 until the stage completes
  const float* denoised;           // H3_STAGE_STEP_X0: planar [24, video_t, video_h, video_w] normalized float32
  int is_device;                   // H3_STAGE_STEP_X0: 1 if denoised is on GPU, 0 if host
  void* cuda_stream;               // active cudaStream_t
  const char* label;               // optional sub-stage / calibration cache key label
  const uint8_t* decoded_rgb;      // H3_STAGE_DECODE_DONE / H3_STAGE_DONE: host RGB24 [decoded_h, decoded_w, 3] preview frame
  int decoded_w, decoded_h;        // dimensions of decoded_rgb (0 when absent)
} h3_progress_event;

typedef void (*h3_progress_fn)(void* ctx, const h3_progress_event* event);

// Reads "key=value" options (the CLI's --key value) and loads the weights. NULL on failure: see h3_error(NULL).
H3_API h3_engine* h3_open(const char* const* options, int count);
// Replaces options; the engine reloads what a change needs (checkpoint, fold LoRAs, weight format) and only updates the rest.
H3_API int h3_set(h3_engine* engine, const char* const* options, int count);
H3_API int h3_render(h3_engine* engine, const h3_inputs* inputs, h3_outputs* outputs);
H3_API void h3_close(h3_engine* engine);
// The last error of `engine`, or of this thread's last h3_open when NULL; "" when none.
H3_API const char* h3_error(const h3_engine* engine);
// sizeof(h3_inputs): a binding written in another language checks itself against it.
H3_API size_t h3_inputs_bytes(void);
// Registers or clears (fn == NULL) an optional live progress/preview callback; zero overhead when NULL.
H3_API void h3_set_progress(h3_engine* engine, h3_progress_fn fn, void* ctx);
typedef enum h3_preview {
  H3_PREVIEW_AUTO = 0,
  H3_PREVIEW_ON = 1,
  H3_PREVIEW_OFF = 2
} h3_preview;

// Returns the parsed preview option (H3_PREVIEW_AUTO, H3_PREVIEW_ON, or H3_PREVIEW_OFF).
H3_API int h3_preview_mode(const h3_engine* engine);

// Returns the output frame rate in frames per second (default 24.0; doubled by Steppe temporal 2x).
H3_API double h3_output_fps(const h3_engine* engine);

// ABI v2 additive exports (self-contained W4A4 quantization, calibration progress, VRAM eviction).
H3_API uint32_t h3_abi_version(void);
H3_API size_t h3_outputs_bytes(void);
H3_API size_t h3_picture_bytes(void);
H3_API h3_engine* h3_open_ex(const char* const* options, int count, h3_progress_fn fn, void* ctx);
H3_API int h3_free_vram(h3_engine* engine);
H3_API int h3_quantize_checkpoint(const char* const* options, int count, const char* out_path,
                                  h3_progress_fn fn, void* ctx);

#ifdef __cplusplus
}
#endif
