#include "models/acestep/fsm.h"

#include "models/acestep/config.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace h3::acestep {

namespace {

std::string trim(std::string_view sv) {
  std::size_t a = 0;
  while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
  std::size_t b = sv.size();
  while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
  return std::string(sv.substr(a, b - a));
}

std::string ascii_lower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  }
  return out;
}

std::string_view fixed_string_for(FsmState s) {
  switch (s) {
    case FsmState::THINK_TAG: return "<think>";
    case FsmState::NEWLINE_AFTER_THINK: return "\n";
    case FsmState::BPM_NAME: return "bpm:";
    case FsmState::CAPTION_NAME: return "caption:";
    case FsmState::DURATION_NAME: return "duration:";
    case FsmState::KEYSCALE_NAME: return "keyscale:";
    case FsmState::LANGUAGE_NAME: return "language:";
    case FsmState::TIMESIG_NAME: return "timesignature:";
    case FsmState::THINK_END_TAG: return "</think>";
    default: return "";
  }
}

bool is_fixed_state(FsmState s) {
  return !fixed_string_for(s).empty();
}

std::string postprocess_caption(std::string_view raw) {
  std::string out;
  std::size_t pos = 0;
  while (pos < raw.size()) {
    std::size_t nl = raw.find('\n', pos);
    if (nl == std::string_view::npos) nl = raw.size();
    const std::string line = trim(raw.substr(pos, nl - pos));
    if (!line.empty()) {
      if (!out.empty()) out.push_back(' ');
      out.append(line);
    }
    pos = nl + 1;
  }
  return out;
}

void deduplicate_push(std::set<std::int32_t>& s, std::vector<std::int32_t>& dst) {
  dst.assign(s.begin(), s.end());
}

}  // namespace

std::size_t SeqHash::operator()(const std::vector<std::int32_t>& v) const noexcept {
  std::size_t h = 14695981039346656037ull;
  for (std::int32_t x : v) {
    h ^= static_cast<std::size_t>(x);
    h *= 1099511628211ull;
  }
  return h;
}

MetadataConstrainedFsm::MetadataConstrainedFsm(const h3::text_encoder::Tokenizer& tokenizer, int max_duration)
    : tok_(tokenizer), max_duration_(max_duration), vocab_size_(tokenizer.vocab_size()) {
  if (auto id = tok_.token_to_id("<|im_end|>")) eos_token_id_ = *id;
  {
    const auto nl = tok_.encode("\n");
    if (!nl.empty()) newline_token_ = nl.back();
    const auto bt = tok_.encode("`");
    if (!bt.empty()) backtick_token_ = bt.back();
  }
  think_end_tokens_ = tok_.encode("</think>");

  token_to_audio_code_.assign(vocab_size_, -1);
  is_audio_code_mask_.assign(vocab_size_, 0);
  for (int c = 0; c <= k_max_audio_code; ++c) {
    const std::string name = "<|audio_code_" + std::to_string(c) + "|>";
    if (const auto id = tok_.token_to_id(name)) {
      if (*id >= 0 && std::size_t(*id) < vocab_size_) {
        audio_code_token_ids_.push_back(*id);
        token_to_audio_code_[std::size_t(*id)] = c;
        is_audio_code_mask_[std::size_t(*id)] = 1;
      }
    }
  }
  if (audio_code_token_ids_.empty()) {
    throw std::runtime_error("fsm: tokenizer contains no <|audio_code_N|> tokens");
  }

  std::vector<std::string> bpms;
  for (int v = k_bpm_min; v <= k_bpm_max; ++v) bpms.push_back(std::to_string(v));
  bpm_tree_ = build_prefix_tree(bpms, "bpm:", "bpm: ");

  std::vector<std::string> durs;
  for (int v = k_duration_min; v <= max_duration_; ++v) durs.push_back(std::to_string(v));
  duration_tree_ = build_prefix_tree(durs, "duration:", "duration: ");

  keyscale_tree_ = build_prefix_tree(valid_keyscales(), "keyscale:", "keyscale: ");
  language_tree_ = build_prefix_tree(valid_languages(), "language:", "language: ");

  std::vector<std::string> tsigs;
  for (int ts : k_valid_time_signatures) tsigs.push_back(std::to_string(ts));
  timesig_tree_ = build_prefix_tree(tsigs, "timesignature:", "timesignature: ");

  reset();
}

PrefixTree MetadataConstrainedFsm::build_prefix_tree(const std::vector<std::string>& values,
                                                   std::string_view match_prefix,
                                                   std::string_view tok_prefix) const {
  std::map<std::vector<std::int32_t>, std::set<std::int32_t>> raw;
  const std::vector<std::int32_t> ctx = tok_.encode(match_prefix);
  for (const auto& val : values) {
    const std::string full = std::string(tok_prefix) + val;
    const std::vector<std::int32_t> full_ids = tok_.encode(full);
    if (full_ids.size() <= ctx.size() || !std::equal(ctx.begin(), ctx.end(), full_ids.begin())) {
      continue;
    }
    const std::vector<std::int32_t> val_ids(full_ids.begin() + ctx.size(), full_ids.end());
    for (std::size_t i = 0; i <= val_ids.size(); ++i) {
      std::vector<std::int32_t> prefix(val_ids.begin(), val_ids.begin() + i);
      if (i < val_ids.size()) {
        raw[prefix].insert(val_ids[i]);
      } else if (newline_token_ >= 0) {
        raw[prefix].insert(newline_token_);
      }
    }
  }
  PrefixTree out;
  for (auto& [k, s] : raw) {
    deduplicate_push(s, out[k]);
  }
  return out;
}

void MetadataConstrainedFsm::reset() {
  state_ = FsmState::THINK_TAG;
  position_in_state_ = 0;
  accumulated_ids_.clear();
  user_queue_.clear();
  current_user_field_.clear();
  caption_after_newline_ = false;
  caption_ending_ = false;
  pending_field_name_.clear();
  caption_token_count_ = 0;
  codes_count_ = 0;
}

void MetadataConstrainedFsm::configure(std::string_view phase, bool stop_at_reasoning, bool skip_caption,
                                       bool skip_language, std::optional<double> target_duration,
                                       const UserMetadata& user_meta) {
  reset();
  phase_ = std::string(phase);
  stop_at_reasoning_ = stop_at_reasoning;
  skip_caption_ = skip_caption;
  skip_language_ = skip_language;
  target_duration_ = target_duration;
  if (target_duration.has_value() && *target_duration > 0.0) {
    target_codes_ = static_cast<int>(std::llround(*target_duration * 5.0));
  } else {
    target_codes_.reset();
  }
  user_meta_ = user_meta;
}

void MetadataConstrainedFsm::notify_prompt_ids(const std::vector<std::int32_t>& prompt_ids) {
  if (phase_ == "codes" && state_ == FsmState::THINK_TAG && !think_end_tokens_.empty() &&
      prompt_ids.size() >= think_end_tokens_.size()) {
    const auto it = std::search(prompt_ids.begin(), prompt_ids.end(),
                                think_end_tokens_.begin(), think_end_tokens_.end());
    if (it != prompt_ids.end()) {
      state_ = FsmState::CODES_GENERATION;
      codes_count_ = 0;
    }
  }
}

bool MetadataConstrainedFsm::is_audio_code_token(std::int32_t id, int* out_code) const {
  if (id < 0 || std::size_t(id) >= token_to_audio_code_.size()) return false;
  const int c = token_to_audio_code_[std::size_t(id)];
  if (c < 0) return false;
  if (out_code) *out_code = c;
  return true;
}

FsmState MetadataConstrainedFsm::next_field_state(std::string_view current_field) const {
  static constexpr std::string_view order[] = {"bpm", "caption", "duration", "keyscale", "language", "timesignature"};
  std::size_t idx = 0;
  bool found = false;
  for (std::size_t i = 0; i < std::size(order); ++i) {
    if (order[i] == current_field) {
      idx = i;
      found = true;
      break;
    }
  }
  if (!found) return FsmState::THINK_END_TAG;
  for (std::size_t i = idx + 1; i < std::size(order); ++i) {
    const std::string_view f = order[i];
    if (f == "caption" && skip_caption_) continue;
    if (f == "language" && skip_language_) continue;
    if (f == "caption") return FsmState::CAPTION_NAME;
    if (f == "duration") return FsmState::DURATION_NAME;
    if (f == "keyscale") return FsmState::KEYSCALE_NAME;
    if (f == "language") return FsmState::LANGUAGE_NAME;
    if (f == "timesignature") return FsmState::TIMESIG_NAME;
  }
  return FsmState::THINK_END_TAG;
}

FsmState MetadataConstrainedFsm::natural_next_state(FsmState s) const {
  switch (s) {
    case FsmState::THINK_TAG: return FsmState::NEWLINE_AFTER_THINK;
    case FsmState::NEWLINE_AFTER_THINK: return FsmState::BPM_NAME;
    case FsmState::BPM_NAME: return FsmState::BPM_VALUE;
    case FsmState::BPM_VALUE: return next_field_state("bpm");
    case FsmState::CAPTION_NAME: return FsmState::CAPTION_VALUE;
    case FsmState::CAPTION_VALUE: return next_field_state("caption");
    case FsmState::DURATION_NAME: return FsmState::DURATION_VALUE;
    case FsmState::DURATION_VALUE: return next_field_state("duration");
    case FsmState::KEYSCALE_NAME: return FsmState::KEYSCALE_VALUE;
    case FsmState::KEYSCALE_VALUE: return next_field_state("keyscale");
    case FsmState::LANGUAGE_NAME: return FsmState::LANGUAGE_VALUE;
    case FsmState::LANGUAGE_VALUE: return next_field_state("language");
    case FsmState::TIMESIG_NAME: return FsmState::TIMESIG_VALUE;
    case FsmState::TIMESIG_VALUE: return FsmState::THINK_END_TAG;
    case FsmState::THINK_END_TAG: return stop_at_reasoning_ ? FsmState::COMPLETED : FsmState::CODES_GENERATION;
    case FsmState::CODES_GENERATION: return FsmState::COMPLETED;
    default: return FsmState::COMPLETED;
  }
}

void MetadataConstrainedFsm::transition_to(FsmState next) {
  state_ = next;
  position_in_state_ = 0;
  accumulated_ids_.clear();
  caption_after_newline_ = false;
  caption_ending_ = false;
  pending_field_name_.clear();
  caption_token_count_ = 0;
}

std::optional<std::string> MetadataConstrainedFsm::user_field_value(std::string_view field) const {
  if (field == "bpm" && user_meta_.bpm.has_value()) return std::to_string(*user_meta_.bpm);
  if (field == "caption" && user_meta_.caption.has_value()) return *user_meta_.caption;
  if (field == "duration" && user_meta_.duration.has_value()) return std::to_string(*user_meta_.duration);
  if (field == "keyscale" && user_meta_.keyscale.has_value()) return *user_meta_.keyscale;
  if (field == "language" && user_meta_.language.has_value()) return *user_meta_.language;
  if (field == "timesignature" && user_meta_.timesignature.has_value()) return *user_meta_.timesignature;
  return std::nullopt;
}

std::vector<std::int32_t> MetadataConstrainedFsm::encode_user_field(std::string_view field,
                                                                    std::string_view value) const {
  const std::string pfx_no_space = std::string(field) + ":";
  const std::string full = std::string(field) + ": " + std::string(value) + "\n";
  const auto pfx_ids = tok_.encode(pfx_no_space);
  const auto full_ids = tok_.encode(full);
  if (full_ids.size() > pfx_ids.size() && std::equal(pfx_ids.begin(), pfx_ids.end(), full_ids.begin())) {
    return std::vector<std::int32_t>(full_ids.begin() + pfx_ids.size(), full_ids.end());
  }
  return tok_.encode(" " + std::string(value) + "\n");
}

std::vector<std::int32_t> MetadataConstrainedFsm::allowed_for_fixed(std::string_view fixed_str) const {
  if (position_in_state_ >= fixed_str.size()) return {};
  const std::string_view rem = fixed_str.substr(position_in_state_);
  for (std::size_t end = rem.size(); end >= 1; --end) {
    const auto ids = tok_.encode(rem.substr(0, end));
    if (ids.size() == 1) return {ids[0]};
  }
  const auto fallback = tok_.encode(rem);
  if (!fallback.empty()) return {fallback[0]};
  return {};
}

void MetadataConstrainedFsm::apply_whitelist(std::vector<float>& scores,
                                             const std::vector<std::int32_t>& allowed) const {
  constexpr float ninf = -std::numeric_limits<float>::infinity();
  std::vector<float> saved;
  saved.reserve(allowed.size());
  for (std::int32_t id : allowed) {
    if (id >= 0 && std::size_t(id) < scores.size()) {
      saved.push_back(scores[std::size_t(id)]);
    } else {
      saved.push_back(ninf);
    }
  }
  std::fill(scores.begin(), scores.end(), ninf);
  for (std::size_t i = 0; i < allowed.size(); ++i) {
    const std::int32_t id = allowed[i];
    if (id >= 0 && std::size_t(id) < scores.size()) {
      scores[std::size_t(id)] = saved[i];
    }
  }
}

void MetadataConstrainedFsm::mask_logits(std::vector<float>& scores) const {
  const_cast<MetadataConstrainedFsm*>(this)->mask_logits_mutable(scores);
}

void MetadataConstrainedFsm::mask_logits_mutable(std::vector<float>& scores) {
  constexpr float ninf = -std::numeric_limits<float>::infinity();
  if (state_ == FsmState::COMPLETED) {
    return;
  }

  if (state_ == FsmState::CODES_GENERATION) {
    if (target_codes_.has_value() && codes_count_ >= *target_codes_) {
      apply_whitelist(scores, {eos_token_id_});
      return;
    }
    for (std::size_t i = 0; i < scores.size(); ++i) {
      if (is_audio_code_mask_[i]) continue;
      if (std::int32_t(i) == eos_token_id_ && (!target_codes_.has_value() || codes_count_ >= *target_codes_)) continue;
      scores[i] = ninf;
    }
    return;
  }

  if (!user_queue_.empty()) {
    apply_whitelist(scores, {user_queue_[0]});
    return;
  }

  if (is_fixed_state(state_)) {
    if (state_ == FsmState::THINK_END_TAG && stop_at_reasoning_) {
      if (position_in_state_ >= fixed_string_for(state_).size()) {
        apply_whitelist(scores, {eos_token_id_});
        return;
      }
    }
    const auto allowed = allowed_for_fixed(fixed_string_for(state_));
    if (!allowed.empty()) {
      apply_whitelist(scores, allowed);
      return;
    }
    transition_to(natural_next_state(state_));
    mask_logits_mutable(scores);
    return;
  }

  auto handle_tree_field = [&](std::string_view fname, const PrefixTree& tree, bool greedy_first) {
    if (accumulated_ids_.empty()) {
      if (const auto uval = user_field_value(fname)) {
        const auto q = encode_user_field(fname, *uval);
        if (!q.empty()) {
          user_queue_ = q;
          current_user_field_ = std::string(fname);
          apply_whitelist(scores, {user_queue_[0]});
          return;
        }
      }
    }
    if (greedy_first && accumulated_ids_.empty()) {
      const auto it = tree.find({});
      if (it != tree.end() && !it->second.empty()) {
        std::int32_t best = it->second[0];
        float best_s = ninf;
        for (std::int32_t tid : it->second) {
          if (tid >= 0 && std::size_t(tid) < scores.size() && scores[std::size_t(tid)] > best_s) {
            best_s = scores[std::size_t(tid)];
            best = tid;
          }
        }
        apply_whitelist(scores, {best});
        return;
      }
    }
    const auto it = tree.find(accumulated_ids_);
    if (it != tree.end() && !it->second.empty()) {
      apply_whitelist(scores, it->second);
    } else if (newline_token_ >= 0) {
      apply_whitelist(scores, {newline_token_});
    }
  };

  if (state_ == FsmState::BPM_VALUE) {
    handle_tree_field("bpm", bpm_tree_, false);
    return;
  }
  if (state_ == FsmState::KEYSCALE_VALUE) {
    handle_tree_field("keyscale", keyscale_tree_, false);
    return;
  }
  if (state_ == FsmState::LANGUAGE_VALUE) {
    handle_tree_field("language", language_tree_, true);
    return;
  }
  if (state_ == FsmState::TIMESIG_VALUE) {
    handle_tree_field("timesignature", timesig_tree_, false);
    return;
  }
  if (state_ == FsmState::DURATION_VALUE) {
    if (accumulated_ids_.empty()) {
      if (const auto uval = user_field_value("duration")) {
        const auto q = encode_user_field("duration", *uval);
        if (!q.empty()) {
          user_queue_ = q;
          current_user_field_ = "duration";
          apply_whitelist(scores, {user_queue_[0]});
          return;
        }
      }
      if (target_duration_.has_value() && *target_duration_ >= k_duration_min && *target_duration_ <= max_duration_) {
        const int target_int = static_cast<int>(std::llround(*target_duration_));
        const auto q = encode_user_field("duration", std::to_string(target_int));
        if (!q.empty()) {
          user_queue_ = q;
          current_user_field_ = "duration";
          apply_whitelist(scores, {user_queue_[0]});
          return;
        }
      }
    }
    handle_tree_field("duration", duration_tree_, false);
    return;
  }

  if (state_ == FsmState::CAPTION_VALUE) {
    if (caption_token_count_ == 0 && !caption_ending_) {
      if (const auto uval = user_field_value("caption")) {
        const auto q = encode_user_field("caption", *uval);
        if (!q.empty()) {
          user_queue_ = q;
          current_user_field_ = "caption";
          apply_whitelist(scores, {user_queue_[0]});
          return;
        }
      }
    }
    if (caption_after_newline_) {
      const auto max_it = std::max_element(scores.begin(), scores.end());
      const auto top_id = static_cast<std::int32_t>(max_it - scores.begin());
      const std::int32_t single[1] = {top_id};
      const std::string top_txt = tok_.decode(single);
      caption_after_newline_ = false;
      if (!top_txt.empty() && top_txt[0] != ' ' && top_txt[0] != '\t') {
        caption_ending_ = true;
        pending_field_name_.clear();
        return;
      }
    }
    if (caption_ending_) {
      return;
    }
    if (backtick_token_ >= 0 && std::size_t(backtick_token_) < scores.size()) {
      scores[std::size_t(backtick_token_)] = ninf;
    }
    for (std::int32_t cid : audio_code_token_ids_) {
      if (cid >= 0 && std::size_t(cid) < scores.size()) scores[std::size_t(cid)] = ninf;
    }
    if (caption_token_count_ >= 512 && newline_token_ >= 0) {
      apply_whitelist(scores, {newline_token_});
    }
  }
}

void MetadataConstrainedFsm::update_state(std::int32_t generated_token_id) {
  if (state_ == FsmState::COMPLETED) return;
  if (state_ == FsmState::CODES_GENERATION) {
    if (generated_token_id == eos_token_id_) {
      transition_to(FsmState::COMPLETED);
    } else if (is_audio_code_token(generated_token_id)) {
      ++codes_count_;
    }
    return;
  }

  if (!user_queue_.empty()) {
    user_queue_.erase(user_queue_.begin());
    if (user_queue_.empty()) {
      const std::string fname = current_user_field_;
      current_user_field_.clear();
      transition_to(next_field_state(fname));
    }
    return;
  }

  const std::int32_t single[1] = {generated_token_id};
  const std::string token_str = tok_.decode(single);

  if (is_fixed_state(state_)) {
    position_in_state_ += token_str.size();
    if (position_in_state_ >= fixed_string_for(state_).size()) {
      if (state_ == FsmState::THINK_END_TAG && stop_at_reasoning_) {
        // Allow one EOS step after closing </think> or mark COMPLETED once EOS hits.
        return;
      }
      transition_to(natural_next_state(state_));
    }
    return;
  }

  if (state_ == FsmState::BPM_VALUE || state_ == FsmState::DURATION_VALUE ||
      state_ == FsmState::KEYSCALE_VALUE || state_ == FsmState::LANGUAGE_VALUE ||
      state_ == FsmState::TIMESIG_VALUE) {
    if (generated_token_id == newline_token_) {
      transition_to(natural_next_state(state_));
    } else {
      accumulated_ids_.push_back(generated_token_id);
    }
    return;
  }

  if (state_ == FsmState::CAPTION_VALUE) {
    ++caption_token_count_;
    if (token_str.find('\n') != std::string::npos) {
      caption_after_newline_ = true;
    } else {
      caption_after_newline_ = false;
    }
    if (caption_ending_) {
      pending_field_name_.append(token_str);
      if (token_str.find(':') != std::string::npos) {
        std::string fname = trim(pending_field_name_);
        while (!fname.empty() && fname.back() == ':') fname.pop_back();
        fname = ascii_lower(trim(fname));
        if (fname == "duration") transition_to(FsmState::DURATION_VALUE);
        else if (fname == "keyscale") transition_to(FsmState::KEYSCALE_VALUE);
        else if (fname == "language") transition_to(FsmState::LANGUAGE_VALUE);
        else if (fname == "timesignature") transition_to(FsmState::TIMESIG_VALUE);
        else transition_to(next_field_state("caption"));
      }
    }
  }
}

std::string build_lm_prompt(std::string_view caption, std::string_view lyrics, bool is_negative,
                            std::string_view phase, std::string_view cot_text,
                            std::string_view negative_prompt) {
  const bool has_neg = !trim(negative_prompt).empty() && trim(negative_prompt) != "NO USER INPUT";
  std::string sys = "# Instruction\n" + std::string(k_default_lm_instruction) + "\n\n";

  if (phase == "codes") {
    const std::string_view cot = is_negative ? "<think>\n</think>" : cot_text;
    const std::string_view cap = (is_negative && has_neg) ? negative_prompt : caption;
    std::string user = "# Caption\n" + std::string(cap) + "\n\n# Lyric\n" + std::string(lyrics) + "\n";
    std::string out = "<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\n" + user +
                      "<|im_end|>\n<|im_start|>assistant\n" + std::string(cot) + "<|im_end|>\n";
    return out;
  }

  std::string user;
  if (is_negative) {
    if (has_neg) user = "# Caption\n" + std::string(negative_prompt) + "\n\n# Lyric\n" + std::string(lyrics) + "\n";
    else user = "# Lyric\n" + std::string(lyrics) + "\n";
  } else {
    user = "# Caption\n" + std::string(caption) + "\n\n# Lyric\n" + std::string(lyrics) + "\n";
  }
  return "<|im_start|>system\n" + sys + "<|im_end|>\n<|im_start|>user\n" + user +
         "<|im_end|>\n<|im_start|>assistant\n";
}

std::string format_metadata_as_cot(const GeneratedMetadata& meta) {
  std::string yaml;
  if (meta.bpm.has_value()) yaml += "bpm: " + std::to_string(*meta.bpm) + "\n";
  if (!meta.caption.empty()) yaml += "caption: " + meta.caption + "\n";
  if (meta.duration.has_value()) yaml += "duration: " + std::to_string(*meta.duration) + "\n";
  if (!meta.keyscale.empty()) yaml += "keyscale: " + meta.keyscale + "\n";
  if (!meta.language.empty()) yaml += "language: " + meta.language + "\n";
  if (!meta.timesignature.empty()) {
    std::string ts = meta.timesignature;
    const auto slash = ts.find('/');
    if (slash != std::string::npos) ts = ts.substr(0, slash);
    yaml += "timesignature: " + ts + "\n";
  }
  return "<think>\n" + yaml + "</think>";
}

void parse_lm_output(std::string_view text, GeneratedMetadata& out_meta, std::vector<int>& out_codes) {
  out_meta = GeneratedMetadata{};
  out_codes.clear();

  // Extract <|audio_code_N|>
  std::size_t pos = 0;
  constexpr std::string_view k_pfx = "<|audio_code_";
  while ((pos = text.find(k_pfx, pos)) != std::string_view::npos) {
    const std::size_t num_start = pos + k_pfx.size();
    const std::size_t end = text.find("|>", num_start);
    if (end == std::string_view::npos) break;
    int code = 0;
    bool ok = (end > num_start);
    for (std::size_t i = num_start; i < end && ok; ++i) {
      if (text[i] < '0' || text[i] > '9') ok = false;
      else code = code * 10 + (text[i] - '0');
    }
    if (ok) out_codes.push_back(code);
    pos = end + 2;
  }

  std::string_view reasoning = text;
  const std::size_t t0 = text.find("<think>");
  if (t0 != std::string_view::npos) {
    const std::size_t start = t0 + 7;
    const std::size_t t1 = text.find("</think>", start);
    reasoning = (t1 != std::string_view::npos) ? text.substr(start, t1 - start) : text.substr(start);
  } else {
    const std::size_t c0 = text.find(k_pfx);
    if (c0 != std::string_view::npos) reasoning = text.substr(0, c0);
  }

  std::string cur_key;
  std::string cur_val;
  auto flush = [&]() {
    if (cur_key.empty()) return;
    if (cur_key == "bpm") {
      out_meta.bpm = std::atoi(trim(cur_val).c_str());
    } else if (cur_key == "caption") {
      out_meta.caption = postprocess_caption(cur_val);
    } else if (cur_key == "duration") {
      out_meta.duration = std::atoi(trim(cur_val).c_str());
    } else if (cur_key == "keyscale") {
      out_meta.keyscale = trim(cur_val);
    } else if (cur_key == "language") {
      out_meta.language = trim(cur_val);
    } else if (cur_key == "timesignature") {
      out_meta.timesignature = trim(cur_val);
    }
    cur_key.clear();
    cur_val.clear();
  };

  std::size_t lp = 0;
  while (lp < reasoning.size()) {
    std::size_t nl = reasoning.find('\n', lp);
    if (nl == std::string_view::npos) nl = reasoning.size();
    std::string_view line = reasoning.substr(lp, nl - lp);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    lp = nl + 1;
    const std::string t = trim(line);
    if (!t.empty() && t[0] == '<') continue;

    if (!line.empty() && line[0] != ' ' && line[0] != '\t') {
      const std::size_t colon = line.find(':');
      if (colon != std::string_view::npos) {
        flush();
        cur_key = ascii_lower(trim(line.substr(0, colon)));
        const std::string_view after = line.substr(colon + 1);
        if (!trim(after).empty()) cur_val = std::string(after);
      }
    } else if (!cur_key.empty()) {
      if (!cur_val.empty()) cur_val.push_back('\n');
      cur_val.append(line);
    }
  }
  flush();
}

std::int32_t sample_logits(std::vector<float>& logits, const std::vector<std::int32_t>& history_ids,
                           const LmSampleParams& params, std::mt19937_64& rng) {
  if (params.repetition_penalty != 1.0f && !history_ids.empty()) {
    std::unordered_set<std::int32_t> seen(history_ids.begin(), history_ids.end());
    for (std::int32_t tid : seen) {
      if (tid < 0 || std::size_t(tid) >= logits.size()) continue;
      float& s = logits[std::size_t(tid)];
      if (!std::isfinite(s)) continue;
      s = (s < 0.0f) ? (s * params.repetition_penalty) : (s / params.repetition_penalty);
    }
  }

  if (params.temperature <= 0.0f) {
    return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  }

  std::vector<std::pair<float, std::int32_t>> cand;
  cand.reserve(1024);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (std::isfinite(logits[i])) cand.emplace_back(logits[i], static_cast<std::int32_t>(i));
  }
  if (cand.empty()) {
    return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  }

  if (params.top_k > 0 && std::size_t(params.top_k) < cand.size()) {
    std::nth_element(cand.begin(), cand.begin() + params.top_k, cand.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(std::size_t(params.top_k));
  }

  std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

  // Note: Python applies top_p on unscaled scores BEFORE temperature divide, then divides by temperature!
  if (params.top_p > 0.0f && params.top_p < 1.0f && cand.size() > 1) {
    const float m0 = cand[0].first;
    double sum_p = 0.0;
    std::vector<double> probs(cand.size());
    for (std::size_t i = 0; i < cand.size(); ++i) {
      probs[i] = std::exp(double(cand[i].first - m0));
      sum_p += probs[i];
    }
    double cum = 0.0;
    std::size_t keep = cand.size();
    for (std::size_t i = 0; i < cand.size(); ++i) {
      cum += probs[i] / sum_p;
      if (cum > double(params.top_p)) {
        keep = std::max<std::size_t>(1, i + 1);
        break;
      }
    }
    cand.resize(keep);
  }

  const float max_v = cand[0].first / params.temperature;
  double sum_w = 0.0;
  std::vector<double> weights(cand.size());
  for (std::size_t i = 0; i < cand.size(); ++i) {
    weights[i] = std::exp(double(cand[i].first / params.temperature - max_v));
    sum_w += weights[i];
  }
  std::uniform_real_distribution<double> uni(0.0, sum_w);
  const double target = uni(rng);
  double cdf = 0.0;
  for (std::size_t i = 0; i < cand.size(); ++i) {
    cdf += weights[i];
    if (cdf >= target) return cand[i].second;
  }
  return cand.back().second;
}

}  // namespace h3::acestep
