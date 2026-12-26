#pragma once

#include <cstddef>
#include <span>

namespace h3::songgen::lm {

inline void penalize_repeats(std::span<float> row, std::span<const char> seen, std::size_t eos, float penalty) {
  for (std::size_t id = 0; id < row.size(); ++id) {
    if (seen[id] && id != eos) {
      row[id] = row[id] < 0.0f ? row[id] * penalty : row[id] / penalty;
    }
  }
}

}  // namespace h3::songgen::lm
