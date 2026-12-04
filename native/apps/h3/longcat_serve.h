#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace h3::cli {

struct LongCatServeConfig {
  bool enabled = false;
  std::filesystem::path model_dir;
  std::filesystem::path vae_path;
  std::filesystem::path lora_a_path;
  std::filesystem::path lora_b_path;
  bool fold_lora = false;
  bool is_v16 = false;
  std::vector<std::filesystem::path> allowed_roots;
};

struct LongCatServer;
struct LongCatServerDeleter {
  void operator()(LongCatServer* p) const;
};

std::unique_ptr<LongCatServer, LongCatServerDeleter> create_longcat_server(const LongCatServeConfig& cfg, int device);

nlohmann::json longcat_health(LongCatServer& srv, int device, const std::string& gpu_name);
nlohmann::json longcat_unload(LongCatServer& srv, int device);
nlohmann::json longcat_generate(LongCatServer& srv, const std::string& body_json, int device);

}  // namespace h3::cli
