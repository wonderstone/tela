#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace h3::cli {

struct AceStepServeConfig {
  bool enabled = false;
  std::filesystem::path checkpoints_dir;
  std::filesystem::path dit_dir;
  std::filesystem::path lm_dir;
  std::filesystem::path text_encoder_dir;
  std::filesystem::path vae_dir;
  std::vector<std::filesystem::path> allowed_roots;
  bool preload = true;
};

struct AceStepServer;
struct AceStepServerDeleter {
  void operator()(AceStepServer* p) const;
};

std::unique_ptr<AceStepServer, AceStepServerDeleter> create_acestep_server(
    const AceStepServeConfig& cfg, int device);

nlohmann::json acestep_health(AceStepServer& srv, int device, const std::string& gpu_name);
nlohmann::json acestep_unload(AceStepServer& srv, int device);
nlohmann::json acestep_load(AceStepServer& srv, const std::string& body_json, int device);
nlohmann::json acestep_generate(AceStepServer& srv, const std::string& body_json, int device);

}  // namespace h3::cli
