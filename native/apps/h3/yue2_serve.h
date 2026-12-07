#pragma once

#include <nlohmann/json.hpp>

#include <memory>
#include <string>
#include <vector>

namespace h3::cli {

struct YuE2ServeConfig {
  bool enabled = false;
  bool preload = true;
  std::string model_dir;
  std::string vae_dir;
  int max_seq = 24576;
  std::vector<std::string> allowed_roots;
};

struct YuE2Server;
struct YuE2ServerDeleter {
  void operator()(YuE2Server* p) const;
};

std::unique_ptr<YuE2Server, YuE2ServerDeleter> create_yue2_server(
    const YuE2ServeConfig& cfg, int device);

nlohmann::json yue2_health(YuE2Server& srv, int device, const std::string& gpu_name);
nlohmann::json yue2_unload(YuE2Server& srv, int device);
nlohmann::json yue2_load(YuE2Server& srv, const std::string& body_json, int device);
nlohmann::json yue2_generate(YuE2Server& srv, const std::string& body_json,
                             const std::string& force_op, int device);

}  // namespace h3::cli
