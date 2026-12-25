#pragma once

#include <nlohmann/json.hpp>

#include <memory>
#include <string>
#include <vector>

namespace h3::cli {

constexpr int k_diffrhythm2_port = 18710;

struct Diffrhythm2ServeConfig {
  bool enabled = false;
  bool preload = true;
  std::string model_dir;         // holds dit/, vocoder/, and optional text_encoder/
  std::string dit_dir;           // overrides <model_dir>/dit
  std::string vocoder_dir;       // overrides <model_dir>/vocoder
  std::string text_encoder_dir;  // overrides <model_dir>/text_encoder
  std::string dtype = "f32";     // DiT layer storage: f32 | bf16 | f16 (math stays FP32)
  double max_duration = 600.0;
  std::vector<std::string> allowed_roots;  // output and cond paths must sit under one of these when non-empty
};

struct Diffrhythm2Server;
struct Diffrhythm2ServerDeleter {
  void operator()(Diffrhythm2Server* p) const;
};

std::unique_ptr<Diffrhythm2Server, Diffrhythm2ServerDeleter> create_diffrhythm2_server(
    const Diffrhythm2ServeConfig& cfg, int device, int port);

nlohmann::json diffrhythm2_health(Diffrhythm2Server& srv, const std::string& gpu_name);
nlohmann::json diffrhythm2_yield(Diffrhythm2Server& srv, const std::string& body_json);
nlohmann::json diffrhythm2_load(Diffrhythm2Server& srv);
nlohmann::json diffrhythm2_generate(Diffrhythm2Server& srv, const std::string& body_json);

}  // namespace h3::cli
