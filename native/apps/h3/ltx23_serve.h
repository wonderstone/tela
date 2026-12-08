#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace h3::cli {

struct Ltx23ServeConfig {
  bool enabled = false;
  bool preload = true;
  std::string dit;
  std::string aux_safetensors;
  std::string gemma;
  std::string tokenizer;
  std::string spatial_upscaler;
  std::string temporal_upscaler;
  std::string precision = "auto";
  std::size_t vram_budget_bytes = 0;
  std::vector<std::string> allowed_roots;
  std::vector<std::string> writable_output_roots;
};

struct Ltx23Server;
struct Ltx23ServerDeleter {
  void operator()(Ltx23Server* p) const;
};

std::unique_ptr<Ltx23Server, Ltx23ServerDeleter> create_ltx23_server(const Ltx23ServeConfig& cfg, int device);

nlohmann::json ltx23_health(Ltx23Server& srv, int device, const std::string& gpu_name);
nlohmann::json ltx23_unload(Ltx23Server& srv, int device);
nlohmann::json ltx23_load(Ltx23Server& srv, const std::string& body_json, int device);
nlohmann::json ltx23_generate(Ltx23Server& srv, const std::string& body_json, int device);

}  // namespace h3::cli
