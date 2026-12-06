#pragma once

#include "engine/stages.h"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace h3::engine {

struct Encoders {
  std::function<void(const h3_inputs&, const Geometry&, bool need_prompt, bool need_sheet, bool need_guide, bool need_sound,
                     bool need_cond_video, bool need_cond_audio)>
      prepare;
  std::function<Prompt(const h3_inputs&, const Geometry&)> prompt;
  std::function<std::vector<Sheet>(const h3_inputs&, const Geometry&)> sheets;
  std::function<Guide(const h3_inputs&, const Geometry&)> guide;
  std::function<Sound(const h3_inputs&, const Geometry&)> sound;
  std::function<CondVideoEncoded(const h3_inputs&, const Geometry&)> cond_video;
  std::function<CondAudioEncoded(const h3_inputs&, const Geometry&)> cond_audio;
};

class Cache {
 public:

  explicit Cache(std::string identity = {}, Encoders encoders = {}) : identity_(std::move(identity)), encoders_(std::move(encoders)) {}

  struct Result {
    const Encoded& encoded;
    bool is_hit;
    double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0, cond_video_ms = 0, cond_audio_ms = 0;
  };

  Result refresh(const h3_inputs& inputs, const Geometry& geometry, bool is_bypass = false);

 private:
  enum Piece { prompt, sheet, guide, sound, cond_video, cond_audio, piece_count };
  using Digest = std::array<std::uint8_t, 32>;
  std::array<Digest, piece_count> compute_piece_digests(const h3_inputs& in, const Geometry& g,
                                                        const std::vector<h3_picture>& pics) const;
  std::array<double, piece_count> load_or_encode_pieces(const h3_inputs& in, const Geometry& g,
                                                        const std::array<bool, piece_count>& need_piece,
                                                        const std::array<bool, piece_count>& cached,
                                                        const std::array<Digest, piece_count>& wanted,
                                                        bool is_bypass, bool run_overlap);
  std::string identity_;
  Encoders encoders_;
  Encoded encoded_;
  std::array<std::optional<Digest>, piece_count> keys_;
};

}
