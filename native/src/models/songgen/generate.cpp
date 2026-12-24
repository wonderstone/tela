#include "h3/songgen_lm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::songgen::lm {

namespace {

void fail(const std::string& what) { throw std::runtime_error("songgen generate: " + what); }

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double uniform(std::mt19937_64& rng) { return double(rng() >> 11) * 0x1.0p-53; }

std::int32_t draw(const std::vector<float>& probs, double total, std::mt19937_64& rng) {
  const double target = uniform(rng) * total;
  double acc = 0.0;
  std::int32_t last = -1;
  for (std::size_t i = 0; i < probs.size(); ++i) {
    if (probs[i] <= 0.0f) continue;
    acc += probs[i];
    last = std::int32_t(i);
    if (acc > target) return last;
  }
  if (last < 0) fail("no token has positive probability");
  return last;
}

void mix_cfg(std::vector<float>& cond, const std::vector<float>& uncond, double coef) {
  const float c = float(coef);
  for (std::size_t i = 0; i < cond.size(); ++i) cond[i] = uncond[i] + (cond[i] - uncond[i]) * c;
}

}  // namespace

Sampling default_sampling(const Config& cfg) {
  Sampling s;
  s.temperature = cfg.temperature;
  s.top_k = cfg.top_k;
  s.residual_top_k = cfg.residual_top_k;
  s.top_p = cfg.top_p;
  s.cfg_coef = cfg.cfg_coef;
  s.repetition_penalty = cfg.repetition_penalty;
  s.record_window = cfg.record_window;
  return s;
}

std::int32_t pick(std::span<float> logits, double temperature, int top_k, double top_p, std::mt19937_64& rng) {
  if (logits.empty()) fail("empty logits");
  if (temperature <= 0.0) return std::int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
  const float inv_t = float(1.0 / temperature);
  float peak = -std::numeric_limits<float>::infinity();
  for (float& x : logits) {
    x *= inv_t;
    peak = std::max(peak, x);
  }
  if (!std::isfinite(peak)) fail("all logits are masked");
  std::vector<float> probs(logits.size());
  double total = 0.0;
  for (std::size_t i = 0; i < logits.size(); ++i) total += probs[i] = std::exp(logits[i] - peak);
  for (float& p : probs) p = float(p / total);

  if (top_p > 0.0) {
    std::vector<std::int32_t> order(probs.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) { return probs[a] > probs[b]; });
    double cum = 0.0;
    for (std::int32_t id : order) {
      const double p = probs[std::size_t(id)];
      if (cum > top_p) probs[std::size_t(id)] = 0.0f;  // audiocraft: drop where cumsum - p > top_p
      cum += p;
    }
  } else if (top_k > 0 && std::size_t(top_k) < probs.size()) {
    std::vector<float> sorted = probs;
    std::nth_element(sorted.begin(), sorted.begin() + (top_k - 1), sorted.end(), std::greater<float>());
    const float kth = sorted[std::size_t(top_k - 1)];
    for (float& p : probs)
      if (p < kth) p = 0.0f;
  }
  double kept = 0.0;
  for (float p : probs) kept += p;
  return draw(probs, kept, rng);
}

Result generate(Model& model, const Request& request) {
  if (!model.loaded()) fail("model not loaded");
  const Config& cfg = model.config();
  const Sampling& sp = request.sampling;
  const int depth = cfg.code_depth, max_delay = cfg.max_delay(), v = cfg.vocab_out;
  const std::size_t d = std::size_t(cfg.dim);
  const bool use_cfg = sp.cfg_coef != 1.0;
  if (request.frames <= 0) fail("frames must be positive");
  if (request.cond_prefix.size() % d != 0 || request.uncond_prefix.size() % d != 0)
    fail("prefix rows must be [rows, dim]");
  if (request.cond_track.size() != request.cond_prefix.size() ||
      request.uncond_track.size() != request.uncond_prefix.size())
    fail("each prefix needs its track rows (the conditioners' second outputs)");
  if (use_cfg && request.uncond_prefix.empty() && !request.cond_prefix.empty())
    fail("cfg_coef != 1 needs uncond_prefix (the null-condition rows)");
  const int columns = 1 + request.frames + max_delay;
  const int prefix_rows = int(std::max(request.cond_prefix.size(), request.uncond_prefix.size()) / d);
  if (prefix_rows + columns > model.capacity())
    fail("prefix + pattern (" + std::to_string(prefix_rows + columns) + " rows) exceeds the capacity " +
         std::to_string(model.capacity()));
  const std::int32_t penalty_limit = std::int32_t(v - 1);  // tmp = min(len(bincount), code_size - 1): EOS is exempt

  Result res;
  res.code_depth = depth;
  const int slots = use_cfg ? 2 : 1;
  const auto t0 = std::chrono::steady_clock::now();
  for (int s = 0; s < slots; ++s) {
    model.reset(s);
    const std::vector<float>& prefix = s == 0 ? request.cond_prefix : request.uncond_prefix;
    const std::vector<float>& track = s == 0 ? request.cond_track : request.uncond_track;
    if (!prefix.empty()) model.append(s, prefix, track, 0);
  }
  res.prefill_ms = ms_since(t0);

  std::vector<std::int32_t> pattern(std::size_t(columns) * depth, cfg.special_token);
  std::vector<char> ended(std::size_t(depth), 0);
  std::deque<std::vector<std::int32_t>> window;  // the last record_window sampled columns (after masking)
  std::mt19937_64 rng(request.seed);
  int cut = request.frames;  // earliest EOS frame of any codebook
  const auto t1 = std::chrono::steady_clock::now();
  for (int c = 1; c < columns; ++c) {
    if (c - 1 - max_delay >= cut) break;  // later columns only fill frames the EOS cut drops
    const std::span<const std::int32_t> input(pattern.data() + std::size_t(c - 1) * depth, std::size_t(depth));
    std::vector<float> logits = model.step(0, input, 1);
    if (use_cfg) mix_cfg(logits, model.step(1, input, 1), sp.cfg_coef);
    ++res.steps;
    if (sp.record_window > 0 && sp.repetition_penalty != 1.0) {
      const float penalty = float(sp.repetition_penalty);
      for (int k = 0; k < depth; ++k) {
        std::vector<char> seen(std::size_t(penalty_limit), 0);
        for (const auto& col : window) {
          const std::int32_t id = col[std::size_t(k)];
          if (id >= 0 && id < penalty_limit) seen[std::size_t(id)] = 1;
        }
        float* row = logits.data() + std::size_t(k) * v;
        for (std::int32_t id = 0; id < penalty_limit; ++id)
          if (seen[std::size_t(id)]) row[id] /= penalty;
      }
    }
    for (std::int32_t id : request.banned_mixed)
      if (id >= 0 && id < v) logits[std::size_t(id)] = -std::numeric_limits<float>::infinity();
    std::vector<std::int32_t> sampled(std::size_t(depth), cfg.special_token);
    for (int k = 0; k < depth; ++k) {
      const int t = c - 1 - cfg.delays[std::size_t(k)];
      if (t < 0 || t >= request.frames || ended[std::size_t(k)]) continue;
      std::span<float> row(logits.data() + std::size_t(k) * v, std::size_t(v));
      if (!request.stop_at_eos) row[std::size_t(cfg.eos_token)] = -std::numeric_limits<float>::infinity();
      const std::int32_t token = pick(row, sp.temperature, k == 0 ? sp.top_k : sp.residual_top_k, sp.top_p, rng);
      sampled[std::size_t(k)] = token;
      if (token == cfg.eos_token) {
        ended[std::size_t(k)] = 1;
        cut = std::min(cut, t);
      }
      pattern[std::size_t(c) * depth + k] = token;
    }
    if (sp.record_window > 0) {
      window.push_back(std::move(sampled));
      if (int(window.size()) > sp.record_window) window.pop_front();
    }
    if (std::all_of(ended.begin(), ended.end(), [](char e) { return e != 0; })) break;
  }
  res.decode_ms = ms_since(t1);
  if (cut <= 0) fail("the model emitted EOS on the first frame");
  res.finish = cut < request.frames ? "eos" : "length";
  res.frames = cut;
  res.codes.assign(std::size_t(depth) * cut, cfg.special_token);
  for (int k = 0; k < depth; ++k)
    for (int t = 0; t < cut; ++t)
      res.codes[std::size_t(k) * cut + t] = pattern[std::size_t(t + 1 + cfg.delays[std::size_t(k)]) * depth + k];
  return res;
}

}  // namespace h3::songgen::lm
