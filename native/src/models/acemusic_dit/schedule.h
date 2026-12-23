#pragma once

#include <vector>

namespace h3::acemusic::schedule {

// torch.linspace(start, end, steps) in FP32 (the scalar CPU formula).
std::vector<float> linspace(float start, float end, int steps);

// Variable-step Adams-Bashforth weights over [end, start] for nodes newest first (dit_sampling.adams_bashforth_weights).
std::vector<double> adams_weights(const std::vector<double>& nodes, double start, double end);

}  // namespace h3::acemusic::schedule
