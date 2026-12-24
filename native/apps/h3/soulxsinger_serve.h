#pragma once

#include "h3/soulxsinger_storage.h"

#include <nlohmann/json.hpp>

#include <memory>
#include <string>
#include <vector>

namespace h3::cli {

constexpr int k_soulxsinger_port = 18690;

struct SoulXSingerServeConfig {
  bool enabled = false;
  bool preload = true;
  int port = k_soulxsinger_port;  // reported by /health
  std::string model_dir;          // holds svc/, rmvpe/, whisper/, dit/, vocoder/
  soulxsinger::Storage storage = soulxsinger::Storage::f32;
  std::vector<int> peer_ports;            // asked to POST peer_yield_path before every (re)load
  std::string peer_yield_path = "/free";  // the release endpoint every h3 serve mode answers
  std::vector<std::string> allowed_roots;  // output paths must sit under one of these when non-empty
  double max_prompt_seconds = 30.0;
  double max_target_seconds = 600.0;
};

struct SoulXSingerServer;
struct SoulXSingerServerDeleter {
  void operator()(SoulXSingerServer* p) const;
};

std::unique_ptr<SoulXSingerServer, SoulXSingerServerDeleter> create_soulxsinger_server(
    const SoulXSingerServeConfig& cfg, int device);

// GET /health: lock-free, answers during a conversion.
nlohmann::json soulxsinger_health(SoulXSingerServer& srv, int device, const std::string& gpu_name);
// POST /yield | /free | /v1/soulxsinger/unload: waits for a running conversion, then releases every GPU weight.
nlohmann::json soulxsinger_yield(SoulXSingerServer& srv, int device);
// POST /v1/soulxsinger/load: yields peers and loads when not resident.
nlohmann::json soulxsinger_load(SoulXSingerServer& srv, int device);
// POST /convert | /v1/audio/svc | /v1/soulxsinger/convert.
nlohmann::json soulxsinger_convert(SoulXSingerServer& srv, const std::string& body_json, int device);

}  // namespace h3::cli
