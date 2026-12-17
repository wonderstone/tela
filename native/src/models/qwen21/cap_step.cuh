#pragma once

#ifdef __CUDACC__
#define H3_CAP_HD __host__ __device__
#else
#define H3_CAP_HD
#endif

namespace h3::qwen21_dit::cap {

H3_CAP_HD inline float guide(float cond, float uncond, float cfg) {
  return cfg == 1.f ? cond : uncond + cfg * (cond - uncond);
}

struct Step {
  float sigma, next;
  bool fresh, first, local;

  H3_CAP_HD float initial(float anchor, float eps) const {
    return fresh ? anchor : (1.f - sigma) * anchor + sigma * eps;
  }

  H3_CAP_HD float reference(float src, float anchor, float eps) const {
    return (1.f - sigma) * (fresh ? anchor : src) + sigma * eps;
  }

  H3_CAP_HD float target(float state, float ref, float anchor) const {
    return fresh ? state + ref - anchor : state;
  }

  H3_CAP_HD float advance(float state, float src, float eps, float mask, float lambda,
                          float v_src, float v_tar) const {
    const float v = fresh ? v_tar - v_src : v_tar - lambda * (v_src - (eps - src));
    const float updated = state + (next - sigma) * v;
    if (!local) return updated;
    const float background = fresh ? src : (1.f - next) * src + next * eps;
    return mask * updated + (1.f - mask) * background;
  }
};

}  // namespace h3::qwen21_dit::cap

#undef H3_CAP_HD
