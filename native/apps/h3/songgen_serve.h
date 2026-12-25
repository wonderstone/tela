#pragma once

#include <nlohmann/json.hpp>

#include <memory>
#include <string>
#include <vector>

namespace h3::cli {

constexpr int k_songgen_port = 18700;

struct SonggenServeConfig {
  bool enabled = false;
  bool preload = true;
  std::string model_dir;       // holds lm/, flow_septoken/ and vae/ (tools/convert_songgen_weights.py)
  std::string tokenizer_dir;   // optional Qwen2 BPE tokenizer dir (vocab.json + merges.txt or tokenizer.json)
  std::string dtype = "bf16";  // LM layers + flow estimator storage: f32 | bf16 | f16 (math stays FP32; VAE FP32)
  double max_duration = 150.0;  // seconds; sizes the LM's K/V caches (capped at lm/config.json max_dur)
  std::vector<std::string> allowed_roots;  // output and conditions paths must sit under one of these; none: no paths
};

struct SonggenServer;
struct SonggenServerDeleter {
  void operator()(SonggenServer* p) const;
};

std::unique_ptr<SonggenServer, SonggenServerDeleter> create_songgen_server(const SonggenServeConfig& cfg, int device,
                                                                           int port);

nlohmann::json songgen_health(SonggenServer& srv, const std::string& gpu_name);
nlohmann::json songgen_yield(SonggenServer& srv, const std::string& body_json);
nlohmann::json songgen_load(SonggenServer& srv);
nlohmann::json songgen_generate(SonggenServer& srv, const std::string& body_json);

}  // namespace h3::cli
