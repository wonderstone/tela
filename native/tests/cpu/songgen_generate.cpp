#include "models/songgen/sampling.h"

#include <array>
#include <cstdio>

int main() {
  std::array logits{4.0f, -4.0f, 3.0f, -2.0f};
  constexpr std::array<char, 4> seen{1, 1, 1, 0};
  constexpr std::size_t eos = 2;
  h3::songgen::lm::penalize_repeats(logits, seen, eos, 2.0f);
  if (logits != std::array{2.0f, -8.0f, 3.0f, -2.0f}) {
    std::fprintf(stderr, "Expected logits [2, -8, 3, -2] (positive seen, negative seen, EOS, unseen), got [%g, %g, %g, %g]\n",
                 logits[0], logits[1], logits[2], logits[3]);
    return 1;
  }
  return 0;
}
