#pragma once

#include "models/vae/video/crisp_geometry.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace h3::vae {

std::vector<std::uint8_t> fit_guide(const std::uint8_t* frames, int count, int width, int height, int feed_w, int feed_h,
                                    int w, int h);

std::vector<std::uint8_t> fit_sheet(const std::uint8_t* rgb, int width, int height, int w, int h);

std::vector<std::uint8_t> resize_frames_lanczos(const std::uint8_t* frames, int count, int width, int height,
                                                int out_w, int out_h);

std::vector<std::uint8_t> fit_frames_center_crop(const std::uint8_t* frames, int count, int width, int height,
                                                 int out_w, int out_h);

struct Tiles {
  std::vector<int> start;
  std::vector<int> length;
  std::vector<int> overlap;
};
Tiles split_tiles(int input_len, int tile_overlap_min, int tile_px = 256, int spatial_ratio = 16);

enum class EncodePrecision : std::uint8_t {
  fp16,
  int8_levels01,
};

struct EncodeTap {
  std::string name;
  int c = 0, t = 0, h = 0, w = 0;
  std::vector<__half> values;
};

class Encoder {
 public:
  explicit Encoder(const std::filesystem::path& checkpoint,
                   EncodePrecision precision = EncodePrecision::fp16);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  static int latent_frames(int frames);
  void set_vram_budget(std::size_t bytes);
  std::size_t scratch_bytes(int frames, int height, int width) const;

  std::vector<float> encode_sheet(const std::uint8_t* rgb, int height, int width,
                                  void* scratch, std::size_t scratch_bytes, cudaStream_t stream) const;

  std::vector<float> encode_guide(const std::uint8_t* frames, int count, int height, int width,
                                  void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                                  std::vector<EncodeTap>* taps = nullptr) const;

  std::vector<float> encode_model_in(const __half* model_in, int count, int height, int width,
                                     void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                                     std::vector<EncodeTap>* taps = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct DecodeTap {
  std::vector<float> blocks;
  std::vector<float> pixels;
};

enum class DecodePrecision : std::uint8_t {
  int8,
  int4,
};

using DecoderArch = crisp::Arch;

namespace crisp {
class Decoder;
}

class Decoder {
 public:
  explicit Decoder(const std::filesystem::path& checkpoint, DecodePrecision precision = DecodePrecision::int8,
                   DecoderArch arch = DecoderArch::automatic);
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  static int output_frames(int latent_t);
  DecoderArch arch() const;
  void set_vram_budget(std::size_t bytes);
  std::size_t scratch_bytes(int t, int h, int w, bool with_f32 = false) const;

  std::vector<std::uint8_t> decode(const float* latent, int t, int h, int w,
                                   void* scratch, std::size_t scratch_bytes, cudaStream_t stream,
                                   std::vector<float>* frames_f32 = nullptr) const;

  DecodeTap decode_tile(const float* post_quant_z, int t, int h, int w,
                        void* scratch, std::size_t scratch_bytes, cudaStream_t stream) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::unique_ptr<crisp::Decoder> crisp_;
};

}
