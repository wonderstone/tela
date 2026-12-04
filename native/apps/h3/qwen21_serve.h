#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace h3::cli {

struct Qwen21ServeConfig {
  bool enabled = false;
  std::filesystem::path te_path;
  std::filesystem::path tok_dir;
  std::filesystem::path vae_path;
  std::filesystem::path dit_path;
  std::vector<std::filesystem::path> allowed_roots;
};

struct Qwen21Server;
struct Qwen21ServerDeleter {
  void operator()(Qwen21Server* p) const;
};

std::unique_ptr<Qwen21Server, Qwen21ServerDeleter> create_qwen21_server(const Qwen21ServeConfig& cfg, int device);

nlohmann::json qwen21_health(Qwen21Server& srv, int device, const std::string& gpu_name);
nlohmann::json qwen21_unload(Qwen21Server& srv, int device);
nlohmann::json qwen21_generate(Qwen21Server& srv, const std::string& body_json, int device);

}  // namespace h3::cli
