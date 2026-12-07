#pragma once

#include <nlohmann/json.hpp>

#include <memory>
#include <string>
#include <vector>

namespace h3::cli {

struct Music3ServeConfig {
  bool enabled = false;
  bool preload = true;
  std::string text_encoder;
  std::string dit;
  std::string vocoder;
  int max_ar_seq = 6144;
  std::vector<std::string> allowed_roots;
};

struct Music3Server;
struct Music3ServerDeleter {
  void operator()(Music3Server* p) const;
};

std::unique_ptr<Music3Server, Music3ServerDeleter> create_music3_server(
    const Music3ServeConfig& cfg, int device);

nlohmann::json music3_health(Music3Server& srv, int device, const std::string& gpu_name);
nlohmann::json music3_unload(Music3Server& srv, int device);
nlohmann::json music3_load(Music3Server& srv, const std::string& body_json, int device);
nlohmann::json music3_generate(Music3Server& srv, const std::string& body_json, int device);

}  // namespace h3::cli
