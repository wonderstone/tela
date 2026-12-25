#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace h3::drama3 {

// Shared M3 (Codebook MTP) <-> M4 (Fish DAC) acoustic codec contract.
// Default Fish DAC checkpoints use 10 RVQ codebooks (1 semantic + 9 residual) with 1024 entries
// each at 44.1 kHz; M3 adds an EOS token at ID 1024 (semantic_vocab_size = 1025).
inline constexpr int k_drama3_sample_rate_hz = 44100;
inline constexpr int k_drama3_num_codebooks = 10;
inline constexpr int k_drama3_num_residual_codebooks = k_drama3_num_codebooks - 1;
inline constexpr int k_drama3_default_codebook_size = 1024;
inline constexpr int k_drama3_default_semantic_codebook_size = k_drama3_default_codebook_size;
inline constexpr int k_drama3_default_semantic_vocab_size =
    k_drama3_default_semantic_codebook_size + 1;
inline constexpr std::uint32_t k_drama3_default_eos_token_id =
    static_cast<std::uint32_t>(k_drama3_default_semantic_codebook_size);

struct Drama3CodecContract {
  int sample_rate_hz = k_drama3_sample_rate_hz;
  int num_codebooks = k_drama3_num_codebooks;
  int semantic_codebook_size = k_drama3_default_semantic_codebook_size;
  int residual_codebook_size = k_drama3_default_codebook_size;
  std::uint32_t eos_token_id = k_drama3_default_eos_token_id;
  std::uint32_t semantic_token_offset = 0;

  int semantic_vocab_size() const {
    validate();
    const std::uint64_t end_semantic = static_cast<std::uint64_t>(semantic_token_offset) +
                                       static_cast<std::uint64_t>(semantic_codebook_size);
    const std::uint64_t min_vocab =
        (static_cast<std::uint64_t>(eos_token_id) + 1ULL > end_semantic)
            ? (static_cast<std::uint64_t>(eos_token_id) + 1ULL)
            : end_semantic;
    if (min_vocab > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("drama3::Drama3CodecContract: semantic_vocab_size overflow");
    }
    return static_cast<int>(min_vocab);
  }

  constexpr int codebook_size_for(int cb) const noexcept {
    return (cb == 0) ? semantic_codebook_size : residual_codebook_size;
  }

  void validate() const {
    if (sample_rate_hz <= 0) {
      throw std::invalid_argument("drama3::Drama3CodecContract: sample_rate_hz must be positive");
    }
    if (num_codebooks <= 0 || num_codebooks > k_drama3_num_codebooks) {
      throw std::invalid_argument("drama3::Drama3CodecContract: num_codebooks must be in [1, 10]");
    }
    if (semantic_codebook_size <= 0 || residual_codebook_size <= 0) {
      throw std::invalid_argument("drama3::Drama3CodecContract: codebook sizes must be positive");
    }
    const std::uint64_t sem_begin = static_cast<std::uint64_t>(semantic_token_offset);
    const std::uint64_t sem_end = sem_begin + static_cast<std::uint64_t>(semantic_codebook_size);
    if (sem_end > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("drama3::Drama3CodecContract: semantic range exceeds int max");
    }
    if (static_cast<std::uint64_t>(eos_token_id) >= sem_begin &&
        static_cast<std::uint64_t>(eos_token_id) < sem_end) {
      throw std::invalid_argument(
          "drama3::Drama3CodecContract: eos_token_id collides with semantic codebook range");
    }
  }
};

}  // namespace h3::drama3
