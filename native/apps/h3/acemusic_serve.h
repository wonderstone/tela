#pragma once

#include <nlohmann/json.hpp>

#include <memory>
#include <string>
#include <vector>

namespace h3::cli {

constexpr int k_acemusic_port = 18650;

struct AceMusicServeConfig {
  bool enabled = false;
  bool preload = true;
  bool lm_f32 = false;   // false: LM layers stay BF16 resident and widen per visit
  bool dit_f32 = false;  // false: DiT towers stay BF16 resident and widen per layer
  std::string model_dir;  // holds lm/, dit/ (with tokenizer/), decoder/
  double max_duration = 600.0;
  std::vector<std::string> allowed_roots;  // output paths must sit under one of these when non-empty
};

struct AceMusicServer;
struct AceMusicServerDeleter {
  void operator()(AceMusicServer* p) const;
};

std::unique_ptr<AceMusicServer, AceMusicServerDeleter> create_acemusic_server(const AceMusicServeConfig& cfg,
                                                                              int device);

nlohmann::json acemusic_health(AceMusicServer& srv, int device, const std::string& gpu_name);
nlohmann::json acemusic_unload(AceMusicServer& srv, int device);
nlohmann::json acemusic_load(AceMusicServer& srv, int device);
nlohmann::json acemusic_generate(AceMusicServer& srv, const std::string& body_json, int device);

}  // namespace h3::cli
