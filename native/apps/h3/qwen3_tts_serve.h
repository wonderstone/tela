#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace h3::cli {

struct Qwen3TtsServeConfig {
  bool enabled = false;
  std::filesystem::path model_dir;
  std::vector<std::filesystem::path> allowed_roots;
  int max_seq = 2048;
  bool vocoder_tf32 = false;
};

struct Qwen3TtsServer;
struct Qwen3TtsServerDeleter {
  void operator()(Qwen3TtsServer* p) const;
};

std::unique_ptr<Qwen3TtsServer, Qwen3TtsServerDeleter> create_qwen3tts_server(
    const Qwen3TtsServeConfig& cfg, int device);

nlohmann::json qwen3tts_health(Qwen3TtsServer& srv, int device, const std::string& gpu_name);
nlohmann::json qwen3tts_voices(Qwen3TtsServer& srv);
nlohmann::json qwen3tts_unload(Qwen3TtsServer& srv, int device);
nlohmann::json qwen3tts_load(Qwen3TtsServer& srv, const std::string& body_json, int device);
nlohmann::json qwen3tts_synthesize(Qwen3TtsServer& srv, const std::string& body_json, int device);

// Streaming synthesis: parses JSON body, calls emit_headers(content_type) once before first chunk,
// then emits raw HTTP body fragments (WAV/PCM bytes or NDJSON lines) via emit_data(data, bytes).
void qwen3tts_stream(Qwen3TtsServer& srv, const std::string& body_json, int device,
                     const std::function<void(const std::string& content_type)>& emit_headers,
                     const std::function<bool(const char* data, std::size_t bytes)>& emit_data);

}  // namespace h3::cli
