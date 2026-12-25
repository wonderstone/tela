// Decoupled SongGeneration natural-language text frontend coordinator (zero-CUDA, CPU-testable).
// Owns Qwen2-7B tokenizer discovery/validation and TextConditioner lifecycle independently of GPU LM/Flow/VAE
// loading so missing or corrupt tokenizer files never block startup or legacy codes/conditions_path generation,
// never produce HTTP 500, and report identical availability in /health and /generate HTTP 400 responses.
#pragma once

#include "h3/songgen_conditioner.h"
#include "songgen_service.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <exception>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>

namespace h3::cli::sg {

class TextFrontend {
 public:
  struct Status {
    bool ready = false;
    std::filesystem::path tokenizer_dir;
    std::string error;
  };

  TextFrontend(std::filesystem::path model_root, std::filesystem::path explicit_tokenizer_dir = {})
      : model_root_(std::move(model_root)), explicit_tokenizer_dir_(std::move(explicit_tokenizer_dir)) {
    probe();
  }

  TextFrontend(const TextFrontend&) = delete;
  TextFrontend& operator=(const TextFrontend&) = delete;

  // Probes and validates Qwen2-7B tokenizer files without throwing; updates availability state.
  Status probe() {
    std::lock_guard<std::mutex> lock(mu_);
    return probe_locked();
  }

  // Best-effort load of TextConditioner after core GPU weights succeed. Never throws.
  bool try_load() {
    try {
      const std::filesystem::path dir = h3::songgen::find_tokenizer_dir(model_root_, explicit_tokenizer_dir_);
      conditioner_.load(model_root_ / "lm", dir);
      std::lock_guard<std::mutex> lock(mu_);
      loaded_ = true;
      ready_ = true;
      tokenizer_dir_ = dir;
      error_.clear();
      return true;
    } catch (const std::exception& e) {
      conditioner_.release();
      {
        std::lock_guard<std::mutex> lock(mu_);
        loaded_ = false;
        ready_ = false;
        tokenizer_dir_.clear();
        error_ = e.what();
      }
      std::fprintf(stderr, "[songgen] text frontend unavailable: %s\n", e.what());
      std::fflush(stderr);
      return false;
    }
  }

  void release() {
    conditioner_.release();
    std::lock_guard<std::mutex> lock(mu_);
    loaded_ = false;
    if (ready_) revalidate_locked();
  }

  bool loaded() const {
    std::lock_guard<std::mutex> lock(mu_);
    return loaded_;
  }

  Status status() {
    std::lock_guard<std::mutex> lock(mu_);
    if (!loaded_ && ready_) revalidate_locked();
    return Status{ready_, tokenizer_dir_, error_};
  }

  void revalidate_locked() {
    try {
      h3::songgen::validate_tokenizer_dir(tokenizer_dir_);
    } catch (...) {
      probe_locked();
    }
  }

  void apply_to_limits(Limits& lim) {
    const Status st = status();
    lim.text_frontend_ready = st.ready;
    lim.text_frontend_error = st.error;
  }

  void fill_health(nlohmann::json& j) {
    const Status st = status();
    j["frontend"] = {{"conditions_path", true}, {"codes", true},        {"text", st.ready},
                     {"style", st.ready},       {"lyrics", st.ready},   {"description", st.ready},
                     {"prompt_audio", false}};
    if (st.ready) {
      j["tokenizer_dir"] = st.tokenizer_dir.string();
    } else {
      j["frontend"]["text_error"] = st.error;
    }
  }

  // Encodes natural-language prompt rows or throws std::invalid_argument (HTTP 400) if unavailable.
  h3::songgen::ConditionRows encode_or_reject(const h3::songgen::TextPrompt& prompt, bool with_uncond) {
    if (!conditioner_.loaded()) try_load();
    if (!conditioner_.loaded()) {
      const Status st = status();
      reject(st.error.empty()
                 ? "natural-language text frontend unavailable (expected vocab.json + merges.txt or tokenizer.json)"
                 : st.error);
    }
    return conditioner_.encode(prompt, with_uncond);
  }

 private:
  Status probe_locked() {
    try {
      const std::filesystem::path dir = h3::songgen::find_tokenizer_dir(model_root_, explicit_tokenizer_dir_);
      ready_ = true;
      tokenizer_dir_ = dir;
      error_.clear();
    } catch (const std::exception& e) {
      ready_ = false;
      tokenizer_dir_.clear();
      error_ = e.what();
    }
    return Status{ready_, tokenizer_dir_, error_};
  }

  std::filesystem::path model_root_;
  std::filesystem::path explicit_tokenizer_dir_;
  h3::songgen::TextConditioner conditioner_;
  mutable std::mutex mu_;
  bool loaded_ = false;
  bool ready_ = false;
  std::filesystem::path tokenizer_dir_;
  std::string error_;
};

}  // namespace h3::cli::sg
