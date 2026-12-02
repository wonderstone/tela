#pragma once

#include "core/safetensors.h"

namespace h3::model::detail {
bool is_convrot256(const TensorView& descriptor);
}
