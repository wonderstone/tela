// lm/contract.py and lm/stages.py helpers over the plan text: its YAML fields (a strict subset parser: top-level
// `key: value` scalars, plain / quoted / block, folded continuation lines), field replacement, duration budgets.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::acemusic::lm::contract {

inline constexpr int k_rate_hz = 25;
inline constexpr int k_music_vocab = 32768;
inline constexpr double k_max_duration = 600.0;
inline constexpr double k_min_auto_duration = 30.0;
inline constexpr int k_max_code_tokens = 15000;
inline constexpr std::uint64_t k_cot_retry_stride = 1000003;
inline constexpr int k_plan_limit = 1024;
inline constexpr int k_plan_attempts = 5;
inline constexpr int k_repeat_limit = 16;                       // a run of one id with a window penalty
inline constexpr int k_repeat_limit_unpenalized = 10 * k_rate_hz;  // without one
inline constexpr int k_repeat_recoveries = 3;

// The plan's fields in the order the model was trained to write them.
inline constexpr const char* k_plan_fields[] = {"bpm", "caption", "duration", "keyscale", "language", "timesignature"};

// A plan the stage retries: unclosed, not a mapping, without a usable duration, or missing given fields.
struct PlanError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Ordered (plan field order) values the request gives.
using Given = std::vector<std::pair<std::string, std::string>>;
// parse_cot_metadata: caption, bpm, keyscale, timesignature, duration, language when present and usable.
using Meta = std::map<std::string, std::string>;

// Python str.strip() whitespace (Unicode White_Space) over UTF-8.
std::string strip(std::string_view s);

// contract.extract_cot: the text through the first "</think>"; complete = whether it was found.
std::string extract_cot(std::string_view text, bool& complete);
Meta parse_cot_metadata(std::string_view cot);
// stages.given_plan_prefix: the plan cut at the first given field written differently (or missing), with that field
// written as given; nullopt when every given field reads as given.
std::optional<std::string> given_plan_prefix(std::string_view text, const Given& given);
// contract.replace_cot_field: one top-level field's span replaced by "key: value", or appended before </think>.
std::string replace_cot_field(std::string_view cot, std::string_view key, std::string_view value);
// contract.inferred_duration_seconds with one unit per second.
double inferred_duration(const Meta& meta);
// contract.code_generation_budget: floor(seconds * 25), seconds in (0, 600].
int code_generation_budget(double seconds);
// Python format(x, ".15g").
std::string format_g15(double x);
// contract.plan_language_text: a YAML scalar that reads back as the string (quoted when YAML would retype it).
std::string plan_language_text(std::string_view language);
// stages.run_stages' given numbers: an integral float prints as an int ("120.0" -> "120").
std::string given_number_text(std::string_view value);

}  // namespace h3::acemusic::lm::contract
