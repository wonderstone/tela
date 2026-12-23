// The released sampling recipe as lm_transformers.pick runs it: stage mask, window repetition penalty, temperature,
// softmax, then truncate() (top-k exactly with ties kept by lowest id, top-p against the whole mass), one draw.
#include "h3/acemusic_lm.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>

namespace h3::acemusic::lm {

namespace {

constexpr double k_min_temperature = 1e-5;
constexpr std::size_t k_first_cut = 256;
constexpr std::size_t k_cut_growth = 8;

void fail(const std::string& what) { throw std::runtime_error("acemusic lm sampler: " + what); }

void read_recipe(const nlohmann::json& j, Recipe& r) {
  if (!j.is_object()) fail("a stage recipe must be an object");
  for (const auto& [key, value] : j.items()) {
    if (key == "temperature") r.temperature = value.get<double>();
    else if (key == "top_k") r.top_k = value.is_null() ? 0 : value.get<int>();
    else if (key == "top_p") r.top_p = value.is_null() ? 1.0 : value.get<double>();
    else if (key == "penalty") r.penalty = value.get<double>();
    else if (key == "window") r.window = value.get<int>();
    else fail("unknown recipe field " + key);
  }
  if (!(r.temperature >= 0.0) || r.top_k < 0 || !(r.top_p > 0.0) || !(r.penalty > 0.0) || r.window < 0)
    fail("recipe values out of range");
}

}  // namespace

Recipes default_recipes() {
  Recipes r;
  r.plan = {.temperature = 0.85, .top_k = 0, .top_p = 0.9, .penalty = 1.0, .window = 0};
  r.abc = {.temperature = 0.85, .top_k = 0, .top_p = 0.9, .penalty = 1.0, .window = 0};
  r.music = {.temperature = 1.0, .top_k = 0, .top_p = 0.95, .penalty = 1.1, .window = 100};
  return r;
}

Recipes read_recipes(const std::filesystem::path& json, Recipes base) {
  std::ifstream in(json, std::ios::binary);
  if (!in) fail("cannot open " + json.string());
  const nlohmann::json j = nlohmann::json::parse(in);
  if (!j.is_object()) fail(json.string() + " must hold an object");
  for (const auto& [stage, recipe] : j.items()) {
    if (stage == "plan") read_recipe(recipe, base.plan);
    else if (stage == "abc") read_recipe(recipe, base.abc);
    else if (stage == "music") read_recipe(recipe, base.music);
    else fail("unknown stage " + stage);
  }
  return base;
}

std::int32_t pick(std::vector<float>& logits, std::span<const std::uint8_t> forbid, const Recipe& recipe,
                  std::span<const std::int32_t> history, Rng& rng) {
  const std::size_t vocab = logits.size();
  if (vocab == 0) fail("empty logits");
  if (forbid.size() != vocab) fail("the stage mask and the logits differ in size");
  constexpr float minus_inf = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < vocab; ++i)
    if (forbid[i]) logits[i] = minus_inf;

  // Window penalty (lm_transformers.penalize): penalty ** count once per occurrence among the last `window` stage
  // tokens, factors rounded to float32; negative logits are multiplied, the others divided.
  if (recipe.window > 0 && recipe.penalty != 1.0 && !history.empty()) {
    const std::size_t window = std::size_t(recipe.window);
    const std::size_t from = history.size() > window ? history.size() - window : 0;
    std::map<std::int32_t, int> counts;
    for (std::size_t i = from; i < history.size(); ++i) ++counts[history[i]];
    for (const auto& [token, count] : counts) {
      if (token < 0 || std::size_t(token) >= vocab) fail("history token outside the vocabulary");
      const float factor = float(std::pow(recipe.penalty, double(count)));
      float& v = logits[std::size_t(token)];
      v = v < 0.0f ? v * factor : v / factor;
    }
  }

  const float temperature = float(std::max(recipe.temperature, k_min_temperature));
  float top = minus_inf;
  for (float& v : logits) {
    v = v / temperature;
    top = std::max(top, v);
  }
  if (!std::isfinite(top)) fail("every token is forbidden or nonfinite");
  std::vector<float> probs(vocab);
  double sum = 0.0;
  for (std::size_t i = 0; i < vocab; ++i) {
    const float e = std::exp(logits[i] - top);
    probs[i] = e;
    sum += e;
  }
  std::vector<std::int32_t> kept;
  kept.reserve(vocab);
  double total = 0.0;
  for (std::size_t i = 0; i < vocab; ++i) {
    probs[i] = float(double(probs[i]) / sum);
    if (probs[i] > 0.0f) {
      kept.push_back(std::int32_t(i));
      total += probs[i];
    }
  }

  // truncate(): one stable descending order (ties by lowest id); top-k keeps a prefix, top-p keeps each token whose
  // preceding mass is below top_p of the whole mass, and always the first.
  const std::size_t limit = recipe.top_k > 0 ? std::min<std::size_t>(std::size_t(recipe.top_k), kept.size())
                                             : kept.size();
  if (limit < kept.size() || recipe.top_p < 1.0) {
    const auto before = [&](std::int32_t a, std::int32_t b) {
      return probs[std::size_t(a)] > probs[std::size_t(b)] ||
             (probs[std::size_t(a)] == probs[std::size_t(b)] && a < b);
    };
    std::size_t cut = limit;
    if (recipe.top_p < 1.0) {
      const double threshold = recipe.top_p * total;
      std::size_t sorted = std::min(limit, k_first_cut);
      for (;;) {
        std::partial_sort(kept.begin(), kept.begin() + std::ptrdiff_t(sorted), kept.end(), before);
        double mass = 0.0;
        std::size_t j = 0;
        for (; j < sorted; ++j) {
          if (j > 0 && mass >= threshold) break;
          mass += probs[std::size_t(kept[j])];
        }
        if (j < sorted || sorted == limit) {
          cut = j;
          break;
        }
        sorted = std::min(limit, sorted * k_cut_growth);
      }
    } else {
      std::partial_sort(kept.begin(), kept.begin() + std::ptrdiff_t(limit), kept.end(), before);
    }
    kept.resize(cut);
    std::sort(kept.begin(), kept.end());
  }

  double mass = 0.0;
  for (const std::int32_t id : kept) mass += probs[std::size_t(id)];
  const double u = rng.uniform() * mass;
  double acc = 0.0;
  for (const std::int32_t id : kept) {
    acc += probs[std::size_t(id)];
    if (u < acc) return id;
  }
  return kept.back();
}

}  // namespace h3::acemusic::lm
