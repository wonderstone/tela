// stages.LMStages.run_stages for one song without the ABC score: the plan stage (given fields forced into the plan,
// malformed plans retried with cot_retry_seed), the duration rules, then the music stage under the repeat guard. Each
// sampling pass prefills its stage prefix into a fresh cache and decodes one token at a time, as
// lm_transformers.AceMusicFlashTransformersLM.sample does.
#include "h3/acemusic_lm.h"

#include "models/acemusic_lm/contract.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace h3::acemusic::lm {

namespace {

namespace fs = std::filesystem;
using contract::PlanError;
using Clock = std::chrono::steady_clock;

void fail(const std::string& what) { throw std::runtime_error("acemusic lm: " + what); }

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

enum class Stage : std::uint8_t { plan, music };

struct Guard {
  int limit = 0;
  std::size_t run_start = 0;  // first id of the trailing run of one id, within the current pass
  bool tripped = false;
};

struct Finish {
  std::string reason;  // "stop", "length", "repeat"
  std::int32_t token = -1;
};

std::string eos_token(const fs::path& lm_dir) {
  const fs::path config = lm_dir / "tokenizer_config.json";
  if (!fs::exists(config)) return "<|endoftext|>";
  std::ifstream in(config, std::ios::binary);
  const nlohmann::json j = nlohmann::json::parse(in);
  if (!j.contains("eos_token") || j.at("eos_token").is_null()) return "<|endoftext|>";
  const nlohmann::json& e = j.at("eos_token");
  return e.is_string() ? e.get<std::string>() : e.at("content").get<std::string>();
}

}  // namespace

struct Engine::Impl {
  Model model;
  Vocab vocab;
  bool loaded = false;
  std::int32_t first = 0, last = 0, think = 0, text_limit = 0;
  std::vector<std::int32_t> stops, cot_stops;
  std::vector<std::uint8_t> plan_forbid, music_forbid;
  Rows plan_head, music_head;

  void setup(const fs::path& lm_dir);
  std::int32_t token(std::string_view text) const;
  Finish sample(Stage stage, const std::vector<std::int32_t>& prefix, std::vector<std::int32_t>& ids,
                std::uint64_t seed, int limit, const Recipe& recipe, StageStats& stats, Guard* guard);
};

std::int32_t Engine::Impl::token(std::string_view text) const {
  const std::optional<std::int32_t> id = vocab.id(text);
  if (!id) fail("the tokenizer has no " + std::string(text));
  return *id;
}

// contract.validate_music_tokenizer / stop_token_ids / cot_stop_token_ids and the stage masks of
// lm_transformers.mask: the plan may write any token but a music token, the music stage only music and end tokens.
void Engine::Impl::setup(const fs::path& lm_dir) {
  first = token("<|00000|>");
  last = token("<|32767|>");
  if (last - first + 1 != contract::k_music_vocab)
    fail("music-token range is not 32768 contiguous ids: first=" + std::to_string(first) +
         " last=" + std::to_string(last));
  for (const int raw : {0, 1, 17, 1024, 32767}) {
    char name[16];
    std::snprintf(name, sizeof(name), "<|%05d|>", raw);
    if (token(name) != first + raw) fail(std::string("music token ") + name + " is not contiguous");
  }
  think = token("</think>");
  if (vocab.encode("</think>") != std::vector<std::int32_t>{think})
    fail("the tokenizer must encode </think> as one special token");
  text_limit = token("<|endoftext|>");
  stops = {token(eos_token(lm_dir)), token("<|im_end|>")};
  std::sort(stops.begin(), stops.end());
  stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
  cot_stops = stops;
  cot_stops.push_back(think);

  const int v = model.vocab();
  if (last >= v) fail("music tokens lie outside the model's vocabulary");
  plan_forbid.assign(std::size_t(v), 0);
  std::fill(plan_forbid.begin() + first, plan_forbid.begin() + last + 1, std::uint8_t(1));
  music_forbid.assign(std::size_t(v), 1);
  std::fill(music_forbid.begin() + first, music_forbid.begin() + last + 1, std::uint8_t(0));
  for (const std::int32_t s : stops) music_forbid[std::size_t(s)] = 0;

  // Rows the head scores: the plan never needs the music rows when they end the table, the music stage never needs
  // a text row (lm_vocab_split.py).
  plan_head = last == v - 1 ? Rows{0, first} : Rows{0, v};
  const bool tail = first >= text_limit &&
                    std::all_of(stops.begin(), stops.end(), [&](std::int32_t s) { return s >= text_limit; });
  music_head = tail ? Rows{text_limit, v} : Rows{0, v};
}

Finish Engine::Impl::sample(Stage stage, const std::vector<std::int32_t>& prefix, std::vector<std::int32_t>& ids,
                            std::uint64_t seed, int limit, const Recipe& recipe, StageStats& stats, Guard* guard) {
  std::vector<std::int32_t> sequence = prefix;
  sequence.insert(sequence.end(), ids.begin(), ids.end());
  const int remaining = std::min(limit - int(ids.size()), model.max_capacity() - int(sequence.size()));
  if (remaining <= 0) return {"length", -1};
  const bool music = stage == Stage::music;
  const Rows head = music ? music_head : plan_head;
  const std::vector<std::uint8_t>& forbid = music ? music_forbid : plan_forbid;
  const std::vector<std::int32_t>& ends = music ? stops : cot_stops;

  model.reserve(int(sequence.size()) + remaining);
  model.reset();
  const auto t0 = Clock::now();
  std::vector<float> logits = model.forward(sequence, 1, head);
  stats.prefill_ms += ms_since(t0);
  stats.prompt_tokens += int(sequence.size());
  ++stats.passes;

  Rng rng(seed);
  std::vector<std::int32_t> history = ids;  // the stage's own tokens, a resumed pass's included
  if (guard) {
    guard->run_start = ids.size();
    guard->tripped = false;
  }
  const auto t1 = Clock::now();
  Finish finish{"length", -1};
  for (int index = 0; index < remaining; ++index) {
    const std::int32_t tok = pick(logits, forbid, recipe, history, rng);
    history.push_back(tok);
    ids.push_back(tok);
    ++stats.tokens;
    if (guard) {
      if (ids.size() - 1 > guard->run_start && tok != ids[ids.size() - 2]) guard->run_start = ids.size() - 1;
      if (ids.size() - guard->run_start >= std::size_t(guard->limit)) {
        guard->tripped = true;
        finish = {"repeat", tok};
        break;
      }
    }
    if (std::find(ends.begin(), ends.end(), tok) != ends.end()) {
      finish = {"stop", tok};
      break;
    }
    if (index + 1 < remaining) logits = model.forward(std::span(&tok, 1), 1, head);
  }
  stats.decode_ms += ms_since(t1);
  return finish;
}

Engine::Engine() : impl_(std::make_unique<Impl>()) {}
Engine::~Engine() = default;

void Engine::load(const std::filesystem::path& lm_dir, const Options& options) {
  release();
  Impl& m = *impl_;
  m.vocab.load(lm_dir / "tokenizer.json");
  m.model.load(lm_dir, options);
  m.setup(lm_dir);
  m.loaded = true;
}

void Engine::release() {
  Impl& m = *impl_;
  m.model.release();
  m.loaded = false;
}

bool Engine::loaded() const noexcept { return impl_ && impl_->loaded; }
Model& Engine::model() noexcept { return impl_->model; }
const Vocab& Engine::vocab() const noexcept { return impl_->vocab; }

Result Engine::run(const Request& request) {
  if (!loaded()) fail("run before load");
  Impl& m = *impl_;
  Result result;
  const std::string user = prepare_user_prompt(request.caption, request.lyrics);
  const std::string chat = build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false");
  const double maximum = request.max_duration > 0.0 ? request.max_duration : contract::k_max_duration;
  const int music_limit = contract::code_generation_budget(request.duration > 0.0 ? request.duration : maximum);

  contract::Given given;
  if (!request.bpm.empty()) given.emplace_back("bpm", contract::given_number_text(request.bpm));
  if (request.duration > 0.0) given.emplace_back("duration", contract::format_g15(std::min(request.duration, maximum)));
  if (!request.keyscale.empty()) given.emplace_back("keyscale", contract::given_number_text(request.keyscale));
  if (!request.language.empty()) given.emplace_back("language", contract::plan_language_text(request.language));
  if (!request.timesignature.empty())
    given.emplace_back("timesignature", contract::given_number_text(request.timesignature));
  const auto given_value = [&](std::string_view key) -> const std::string* {
    for (const auto& [k, v] : given)
      if (k == key) return &v;
    return nullptr;
  };

  // ---- plan --------------------------------------------------------------------------------------------------------
  const std::vector<std::int32_t> plan_prefix = m.vocab.encode(chat);
  std::vector<std::int32_t> ids;
  int attempt = 0, corrections = 0;
  std::string plan;
  contract::Meta meta;
  double duration = 0.0;
  for (;;) {
    if (ids.empty())
      if (const std::string* bpm = given_value("bpm")) ids = m.vocab.encode("<think>\nbpm: " + *bpm + "\n");
    const std::uint64_t seed = request.seed + std::uint64_t(attempt) * contract::k_cot_retry_stride;
    m.sample(Stage::plan, plan_prefix, ids, seed, contract::k_plan_limit, request.sampling.plan, result.plan_stats,
             nullptr);
    try {
      bool complete = false;
      plan = contract::extract_cot(m.vocab.decode(ids), complete);
      if (!complete) throw PlanError("the language model did not close the plan");
      if (const std::optional<std::string> forced = contract::given_plan_prefix(plan, given)) {
        // Each pass fixes at least one field; a model that drops the supplied prefix must not loop forever.
        if (++corrections > int(given.size())) throw PlanError("the model did not retain the requested plan fields");
        ++result.plan_corrections;
        ids = m.vocab.encode(*forced);
        continue;
      }
      meta = contract::parse_cot_metadata(plan);
      if (given_value("duration")) {
        duration = contract::inferred_duration(meta);
      } else {
        const double ceiling = std::min(contract::k_max_duration, double(contract::k_max_code_tokens) / contract::k_rate_hz);
        duration = std::max(contract::k_min_auto_duration, std::min(contract::inferred_duration(meta), ceiling));
      }
    } catch (const PlanError& error) {
      if (++attempt >= contract::k_plan_attempts)
        fail(std::string("the plan stayed malformed after ") + std::to_string(attempt) + " attempts: " + error.what());
      std::fprintf(stderr, "[acemusic:lm] plan attempt %d rejected (%s); retrying\n", attempt, error.what());
      corrections = 0;
      ids.clear();
      continue;
    }
    break;
  }
  result.plan_attempts = attempt + 1;
  duration = std::min(duration, maximum);
  if (duration != contract::inferred_duration(meta)) {
    contract::code_generation_budget(duration);
    plan = contract::replace_cot_field(plan, "duration", contract::format_g15(duration));
    meta = contract::parse_cot_metadata(plan);
  }
  const auto meta_value = [&](const char* key) {
    const auto it = meta.find(key);
    return it == meta.end() ? std::string() : it->second;
  };
  result.plan = plan;
  result.condition = Condition{.caption = meta.contains("caption") ? meta.at("caption") : request.caption,
                               .lyrics = request.lyrics,
                               .duration_seconds = duration,
                               .bpm = meta_value("bpm"),
                               .timesignature = meta_value("timesignature"),
                               .keyscale = meta_value("keyscale"),
                               .vocal_language = meta_value("language"),
                               .caption_source = meta.contains("caption") ? "cot" : "user_input"};

  // ---- music tokens ------------------------------------------------------------------------------------------------
  const std::vector<std::int32_t> music_prefix = m.vocab.encode(chat + plan + "\n\n");
  const Recipe& recipe = request.sampling.music;
  Guard guard{.limit = recipe.penalty > 1.0 && recipe.window > 0 ? contract::k_repeat_limit
                                                                 : contract::k_repeat_limit_unpenalized};
  ids.clear();
  int recoveries = 0;
  Finish finish;
  for (;;) {
    const std::uint64_t seed = request.seed + 1 + std::uint64_t(recoveries);
    finish = m.sample(Stage::music, music_prefix, ids, seed, music_limit, recipe, result.music_stats, &guard);
    if (!guard.tripped) break;
    const std::int32_t repeated = ids.back();
    const std::size_t run = ids.size() - guard.run_start;
    ids.resize(guard.run_start);  // back to before the run, as RepeatGuard.rewind
    std::fprintf(stderr, "[acemusic:lm:warn] the language model wrote token %d %zu times in a row after %zu music-stage "
                         "tokens%s\n",
                 repeated, run, ids.size(), recoveries < contract::k_repeat_recoveries ? "; resampling from before it" : "");
    if (recoveries >= contract::k_repeat_recoveries)
      fail("the music stage repeated one token " + std::to_string(run) + " times, " + std::to_string(recoveries + 1) +
           " times in this song");
    ++recoveries;
  }
  result.repeat_recoveries = recoveries;
  result.music_finish = finish.reason;
  for (const std::int32_t id : ids)
    if (id >= m.first && id <= m.last) result.music_tokens.push_back(id - m.first);
  if (result.music_tokens.empty()) fail("the language model emitted no music tokens");
  return result;
}

}  // namespace h3::acemusic::lm
