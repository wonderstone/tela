#include "qwen3_tts_serve.h"

#include "core/check.h"
#include "models/qwen3_tts/qwen3_tts.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::cli {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::pair<double, double> query_vram_mb(int device) {
  CUDA_CHECK(cudaSetDevice(device));
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  constexpr double mb = 1024.0 * 1024.0;
  return {static_cast<double>(free_b) / mb, static_cast<double>(total_b) / mb};
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::filesystem::path utf8_to_path(const std::string& raw) {
  return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(raw.data()), raw.size()));
}

std::filesystem::path validate_allowed_path(const std::string& raw,
                                            const std::vector<std::filesystem::path>& allowed_roots,
                                            const char* label, bool must_exist,
                                            bool require_wav_ext = false) {
  if (raw.empty() || raw.find('\0') != std::string::npos) {
    throw std::invalid_argument(std::string("qwen3tts: empty or NUL in ") + label + " path");
  }
  if (raw.size() >= 2 && ((raw[0] == '\\' && raw[1] == '\\') || (raw[0] == '/' && raw[1] == '/'))) {
    throw std::invalid_argument(std::string("qwen3tts: UNC path rejected for ") + label);
  }
  if (raw.size() > 2 && raw.find(':', 2) != std::string::npos) {
    throw std::invalid_argument(std::string("qwen3tts: ADS/colon path rejected for ") + label);
  }
  const std::filesystem::path p = utf8_to_path(raw);
  for (const auto& part : p) {
    if (part == "..") {
      throw std::invalid_argument(std::string("qwen3tts: parent traversal '..' rejected for ") + label);
    }
  }
  std::error_code ec;
  if (must_exist && !std::filesystem::exists(p, ec)) {
    throw std::invalid_argument(std::string("qwen3tts: missing ") + label + " path: " + raw);
  }
  const std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
  if (ec) throw std::invalid_argument(std::string("qwen3tts: invalid ") + label + " path: " + raw);
  const std::filesystem::path norm = canon.lexically_normal();
  if (require_wav_ext && to_lower_ascii(norm.extension().string()) != ".wav") {
    throw std::invalid_argument(std::string("qwen3tts: ") + label + " must have .wav extension");
  }

  if (!allowed_roots.empty()) {
    std::string norm_l = to_lower_ascii(norm.string());
    bool ok = false;
    for (const auto& r : allowed_roots) {
      std::error_code rec;
      const auto r_canon = std::filesystem::weakly_canonical(r, rec);
      if (rec) continue;
      std::string r_l = to_lower_ascii(r_canon.lexically_normal().string());
      while (!r_l.empty() && (r_l.back() == '\\' || r_l.back() == '/')) r_l.pop_back();
      if (norm_l == r_l ||
          (norm_l.size() > r_l.size() && norm_l.compare(0, r_l.size(), r_l) == 0 &&
           (norm_l[r_l.size()] == '\\' || norm_l[r_l.size()] == '/'))) {
        ok = true;
        break;
      }
    }
    if (!ok) {
      throw std::invalid_argument(std::string("qwen3tts: path outside allowed_roots for ") + label);
    }
  }
  return norm;
}

std::string model_type_str(h3::qwen3_tts::ModelType t) {
  switch (t) {
    case h3::qwen3_tts::ModelType::custom_voice: return "custom_voice";
    case h3::qwen3_tts::ModelType::base: return "base";
    case h3::qwen3_tts::ModelType::voice_design: return "voice_design";
  }
  return "unknown";
}

std::string model_size_str(h3::qwen3_tts::ModelSize s) {
  return (s == h3::qwen3_tts::ModelSize::b0_6) ? "0b6" : "1b7";
}

std::string base64_encode(const std::uint8_t* data, std::size_t len) {
  static constexpr char k_b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (std::size_t i = 0; i < len; i += 3) {
    const std::uint32_t b0 = data[i];
    const std::uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0u;
    const std::uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0u;
    const std::uint32_t tri = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(k_b64[(tri >> 18) & 0x3Fu]);
    out.push_back(k_b64[(tri >> 12) & 0x3Fu]);
    out.push_back((i + 1 < len) ? k_b64[(tri >> 6) & 0x3Fu] : '=');
    out.push_back((i + 2 < len) ? k_b64[tri & 0x3Fu] : '=');
  }
  return out;
}

void float_to_pcm16(const float* src, int count, std::vector<std::int16_t>& dst) {
  dst.resize(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    const float v = std::clamp(src[i], -1.0f, 1.0f);
    dst[i] = static_cast<std::int16_t>(std::lround(v * 32767.0f));
  }
}

std::vector<std::uint8_t> streaming_wav_header(int sample_rate) {
  std::vector<std::uint8_t> hdr(44, 0);
  const std::uint32_t data_bytes = 0x7FFFF000u;
  const std::uint32_t riff_size = data_bytes + 36u;
  const std::uint32_t fmt_size = 16u;
  const std::uint16_t audio_fmt = 1u;
  const std::uint16_t channels = 1u;
  const std::uint32_t sr = static_cast<std::uint32_t>(sample_rate);
  const std::uint32_t byte_rate = sr * 2u;
  const std::uint16_t align = 2u;
  const std::uint16_t bits = 16u;
  std::memcpy(hdr.data() + 0, "RIFF", 4);
  std::memcpy(hdr.data() + 4, &riff_size, 4);
  std::memcpy(hdr.data() + 8, "WAVEfmt ", 8);
  std::memcpy(hdr.data() + 16, &fmt_size, 4);
  std::memcpy(hdr.data() + 20, &audio_fmt, 2);
  std::memcpy(hdr.data() + 22, &channels, 2);
  std::memcpy(hdr.data() + 24, &sr, 4);
  std::memcpy(hdr.data() + 28, &byte_rate, 4);
  std::memcpy(hdr.data() + 32, &align, 2);
  std::memcpy(hdr.data() + 34, &bits, 2);
  std::memcpy(hdr.data() + 36, "data", 4);
  std::memcpy(hdr.data() + 40, &data_bytes, 4);
  return hdr;
}

void ensure_model_loaded(h3::qwen3_tts::Qwen3TTS& tts, const Qwen3TtsServeConfig& cfg,
                         const std::filesystem::path& target_dir, std::filesystem::path& cur_dir,
                         bool tf32) {
  if (tts.is_loaded() && cur_dir == target_dir) {
    tts.vocoder().set_use_tf32(tf32);
    return;
  }
  h3::qwen3_tts::LoadOptions lo;
  lo.max_seq = cfg.max_seq;
  lo.vocoder_tf32 = tf32;
  tts.load(target_dir, lo);
  cur_dir = target_dir;
}

h3::qwen3_tts::GenerateRequest parse_request(const nlohmann::json& j, const Qwen3TtsServeConfig& cfg,
                                             std::filesystem::path& out_path) {
  h3::qwen3_tts::GenerateRequest req;
  if (!j.contains("text") || !j["text"].is_string() || j["text"].get<std::string>().empty()) {
    throw std::invalid_argument("qwen3tts: 'text' is required");
  }
  req.text = j.at("text").get<std::string>();
  if (j.contains("speaker") && j["speaker"].is_string()) req.speaker = j["speaker"].get<std::string>();
  if (j.contains("language") && j["language"].is_string()) req.language = j["language"].get<std::string>();
  if (j.contains("instruct") && j["instruct"].is_string()) req.instruct = j["instruct"].get<std::string>();
  if (j.contains("non_streaming_mode") && j["non_streaming_mode"].is_boolean()) {
    req.non_streaming_mode = j["non_streaming_mode"].get<bool>();
  }
  if (j.contains("greedy") && j["greedy"].is_boolean()) req.greedy = j["greedy"].get<bool>();

  auto& s = req.sampling;
  if (j.contains("do_sample")) s.do_sample = j.at("do_sample").get<bool>();
  if (j.contains("top_k")) s.top_k = j.at("top_k").get<int>();
  if (j.contains("top_p")) s.top_p = j.at("top_p").get<float>();
  if (j.contains("temperature")) s.temperature = j.at("temperature").get<float>();
  if (j.contains("repetition_penalty")) s.repetition_penalty = j.at("repetition_penalty").get<float>();
  if (j.contains("subtalker_dosample")) s.subtalker_dosample = j.at("subtalker_dosample").get<bool>();
  if (j.contains("subtalker_top_k")) s.subtalker_top_k = j.at("subtalker_top_k").get<int>();
  if (j.contains("subtalker_top_p")) s.subtalker_top_p = j.at("subtalker_top_p").get<float>();
  if (j.contains("subtalker_temperature")) s.subtalker_temperature = j.at("subtalker_temperature").get<float>();
  if (j.contains("max_new_tokens")) s.max_new_tokens = j.at("max_new_tokens").get<int>();
  if (j.contains("seed")) s.seed = j.at("seed").get<std::uint64_t>();
  if (j.contains("use_cuda_graph")) s.use_cuda_graph = j.at("use_cuda_graph").get<bool>();

  if (j.contains("ref_audio") && j["ref_audio"].is_string() && !j["ref_audio"].get<std::string>().empty()) {
    req.ref_audio_path = validate_allowed_path(j["ref_audio"].get<std::string>(), cfg.allowed_roots, "ref_audio", true);
  }
  if (j.contains("ref_text") && j["ref_text"].is_string()) req.ref_text = j["ref_text"].get<std::string>();
  if (j.contains("x_vector_only_mode") && j["x_vector_only_mode"].is_boolean()) {
    req.x_vector_only_mode = j["x_vector_only_mode"].get<bool>();
  } else if (j.contains("x_vector_only") && j["x_vector_only"].is_boolean()) {
    req.x_vector_only_mode = j["x_vector_only"].get<bool>();
  }
  if (j.contains("icl_min_trailing_silence_ms") && j["icl_min_trailing_silence_ms"].is_number_integer()) {
    req.icl_min_trailing_silence_ms = std::clamp(j["icl_min_trailing_silence_ms"].get<int>(), 0, 5000);
  }

  if (j.contains("out") && j["out"].is_string() && !j["out"].get<std::string>().empty()) {
    out_path = validate_allowed_path(j["out"].get<std::string>(), cfg.allowed_roots, "out", false, /*require_wav_ext=*/true);
  }
  return req;
}

}  // namespace

struct Qwen3TtsServer {
  Qwen3TtsServeConfig cfg;
  int device = 0;
  std::mutex mu;
  std::atomic<std::uint64_t> renders{0};
  h3::qwen3_tts::Qwen3TTS tts;
  std::filesystem::path loaded_dir;
};

void Qwen3TtsServerDeleter::operator()(Qwen3TtsServer* p) const { delete p; }

std::unique_ptr<Qwen3TtsServer, Qwen3TtsServerDeleter> create_qwen3tts_server(
    const Qwen3TtsServeConfig& cfg, int device) {
  CUDA_CHECK(cudaSetDevice(device));
  auto srv = std::unique_ptr<Qwen3TtsServer, Qwen3TtsServerDeleter>(new Qwen3TtsServer());
  srv->cfg = cfg;
  srv->device = device;
  if (!cfg.model_dir.empty()) {
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(cfg.model_dir, ec);
    srv->cfg.model_dir = ec ? cfg.model_dir.lexically_normal() : canon.lexically_normal();
    ensure_model_loaded(srv->tts, srv->cfg, srv->cfg.model_dir, srv->loaded_dir, cfg.vocoder_tf32);
  }
  return srv;
}

nlohmann::json qwen3tts_health(Qwen3TtsServer& srv, int device, const std::string& gpu_name) {
  std::lock_guard<std::mutex> lock(srv.mu);
  const auto [free_mb, total_mb] = query_vram_mb(device);
  nlohmann::json out{
      {"ok", true},
      {"ready", true},
      {"mode", "qwen3tts"},
      {"gpu", gpu_name},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
      {"model_loaded", srv.tts.is_loaded()},
      {"model_dir", srv.loaded_dir.string()},
      {"renders", srv.renders.load(std::memory_order_relaxed)},
  };
  if (srv.tts.is_loaded()) {
    out["model_type"] = model_type_str(srv.tts.config().type);
    out["model_size"] = model_size_str(srv.tts.config().size);
    out["sample_rate"] = srv.tts.config().vocoder.output_sample_rate;
    out["heap_mb"] = static_cast<double>(srv.tts.vram_used_bytes()) / (1024.0 * 1024.0);
  }
  return out;
}

nlohmann::json qwen3tts_voices(Qwen3TtsServer& srv) {
  std::lock_guard<std::mutex> lock(srv.mu);
  if (!srv.tts.is_loaded()) {
    return {{"ok", true}, {"model_loaded", false}, {"speakers", nlohmann::json::array()}, {"languages", nlohmann::json::array()}};
  }
  const auto& cfg = srv.tts.config();
  std::vector<std::string> speakers;
  for (const auto& [k, _] : cfg.talker.spk_id) speakers.push_back(k);
  std::sort(speakers.begin(), speakers.end());
  std::vector<std::string> langs{"auto"};
  for (const auto& [k, _] : cfg.talker.codec_language_id) langs.push_back(k);
  std::sort(langs.begin(), langs.end());
  return {
      {"ok", true},
      {"model_loaded", true},
      {"model_dir", srv.loaded_dir.string()},
      {"model_type", model_type_str(cfg.type)},
      {"model_size", model_size_str(cfg.size)},
      {"sample_rate", cfg.vocoder.output_sample_rate},
      {"supports_instruct", cfg.type == h3::qwen3_tts::ModelType::voice_design ||
                                (cfg.type == h3::qwen3_tts::ModelType::custom_voice && cfg.size == h3::qwen3_tts::ModelSize::b1_7)},
      {"supports_voice_clone", cfg.type == h3::qwen3_tts::ModelType::base},
      {"speakers", speakers},
      {"languages", langs},
  };
}

nlohmann::json qwen3tts_unload(Qwen3TtsServer& srv, int device) {
  std::lock_guard<std::mutex> lock(srv.mu);
  srv.tts.unload();
  srv.loaded_dir.clear();
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {{"ok", true}, {"unloaded", true}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb}};
}

nlohmann::json qwen3tts_load(Qwen3TtsServer& srv, const std::string& body_json, int device) {
  const auto j = nlohmann::json::parse(body_json);
  const auto model_path = validate_allowed_path(j.at("model_dir").get<std::string>(), srv.cfg.allowed_roots, "model_dir", true);
  const bool tf32 = j.value("tf32", srv.cfg.vocoder_tf32);
  std::lock_guard<std::mutex> lock(srv.mu);
  CUDA_CHECK(cudaSetDevice(device));
  const auto t0 = Clock::now();
  ensure_model_loaded(srv.tts, srv.cfg, model_path, srv.loaded_dir, tf32);
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {
      {"ok", true},
      {"model_dir", srv.loaded_dir.string()},
      {"model_type", model_type_str(srv.tts.config().type)},
      {"model_size", model_size_str(srv.tts.config().size)},
      {"load_ms", ms_since(t0)},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
  };
}

nlohmann::json qwen3tts_synthesize(Qwen3TtsServer& srv, const std::string& body_json, int device) {
  const auto wall_t0 = Clock::now();
  const auto j = nlohmann::json::parse(body_json);
  std::filesystem::path out_path;
  auto req = parse_request(j, srv.cfg, out_path);
  const bool return_b64 = j.value("return_wav_base64", false);
  if (out_path.empty() && !return_b64) {
    throw std::invalid_argument("qwen3tts: 'out' or 'return_wav_base64=true' is required");
  }
  const bool tf32 = j.value("tf32", srv.cfg.vocoder_tf32);
  std::filesystem::path target_dir = srv.cfg.model_dir;
  if (j.contains("model_dir") && j["model_dir"].is_string() && !j["model_dir"].get<std::string>().empty()) {
    target_dir = validate_allowed_path(j["model_dir"].get<std::string>(), srv.cfg.allowed_roots, "model_dir", true);
  }
  if (target_dir.empty()) throw std::invalid_argument("qwen3tts: no model_dir configured");

  h3::qwen3_tts::GenerateResult res;
  std::string mtype;
  std::string msize;
  double load_ms = 0.0;
  {
    std::lock_guard<std::mutex> lock(srv.mu);
    CUDA_CHECK(cudaSetDevice(device));
    const auto tl0 = Clock::now();
    const bool reloaded = !srv.tts.is_loaded() || srv.loaded_dir != target_dir;
    ensure_model_loaded(srv.tts, srv.cfg, target_dir, srv.loaded_dir, tf32);
    if (reloaded) load_ms = ms_since(tl0);

    res = srv.tts.synthesize(req);
    mtype = model_type_str(srv.tts.config().type);
    msize = model_size_str(srv.tts.config().size);
    srv.renders.fetch_add(1, std::memory_order_relaxed);
  }

  if (!out_path.empty()) {
    h3::qwen3_tts::write_wav_pcm16(out_path, res.wav.data(), res.wav.size(), res.sample_rate);
  }

  const double audio_s = (res.sample_rate > 0) ? (double(res.wav.size()) / double(res.sample_rate)) : 0.0;
  const double wall_ms = ms_since(wall_t0);
  const double rtf = (audio_s > 0.0) ? ((res.total_ms / 1000.0) / audio_s) : 0.0;

  nlohmann::json resp{
      {"ok", true},
      {"out", out_path.string()},
      {"model_type", mtype},
      {"model_size", msize},
      {"sample_rate", res.sample_rate},
      {"samples", res.wav.size()},
      {"frames", res.frames},
      {"audio_s", audio_s},
      {"load_ms", load_ms},
      {"prefill_ms", res.prefill_ms},
      {"decode_ms", res.decode_ms},
      {"vocoder_ms", res.vocoder_ms},
      {"total_ms", res.total_ms},
      {"wall_ms", wall_ms},
      {"rtf", rtf},
  };
  if (return_b64) {
    std::vector<std::int16_t> pcm;
    float_to_pcm16(res.wav.data(), static_cast<int>(res.wav.size()), pcm);
    resp["pcm16_b64"] = base64_encode(reinterpret_cast<const std::uint8_t*>(pcm.data()),
                                      pcm.size() * sizeof(std::int16_t));
  }
  return resp;
}

void qwen3tts_stream(Qwen3TtsServer& srv, const std::string& body_json, int device,
                     const std::function<void(const std::string& content_type)>& emit_headers,
                     const std::function<bool(const char* data, std::size_t bytes)>& emit_data) {
  const auto wall_t0 = Clock::now();
  const auto j = nlohmann::json::parse(body_json);
  std::filesystem::path out_path;
  auto req = parse_request(j, srv.cfg, out_path);
  const std::string format = j.value("format", std::string("wav_stream"));
  const int first_chunk_frames = j.value("first_chunk_frames", 12);
  const int step_chunk_frames = j.value("step_chunk_frames", 24);
  if (first_chunk_frames < 1 || first_chunk_frames > 128 || step_chunk_frames < 1 || step_chunk_frames > 128) {
    throw std::invalid_argument("qwen3tts: streaming chunk frames must be within [1, 128]");
  }
  const bool tf32 = j.value("tf32", srv.cfg.vocoder_tf32);

  std::filesystem::path target_dir = srv.cfg.model_dir;
  if (j.contains("model_dir") && j["model_dir"].is_string() && !j["model_dir"].get<std::string>().empty()) {
    target_dir = validate_allowed_path(j["model_dir"].get<std::string>(), srv.cfg.allowed_roots, "model_dir", true);
  }
  if (target_dir.empty()) throw std::invalid_argument("qwen3tts: no model_dir configured");

  const bool is_ndjson = (format == "ndjson");
  const bool is_raw_pcm = (format == "pcm_s16le");
  const std::string ctype = is_ndjson ? "application/x-ndjson" : (is_raw_pcm ? "audio/pcm" : "audio/wav");

  std::lock_guard<std::mutex> lock(srv.mu);
  CUDA_CHECK(cudaSetDevice(device));
  ensure_model_loaded(srv.tts, srv.cfg, target_dir, srv.loaded_dir, tf32);

  emit_headers(ctype);
  const int sr = srv.tts.config().vocoder.output_sample_rate;
  if (!is_ndjson && !is_raw_pcm) {
    const auto hdr = streaming_wav_header(sr);
    if (!emit_data(reinterpret_cast<const char*>(hdr.data()), hdr.size())) return;
  }

  std::vector<std::int16_t> pcm;
  double ttfa_ms = -1.0;
  int chunk_idx = 0;
  bool client_aborted = false;
  const auto res = srv.tts.synthesize_streaming(
      req,
      [&](const float* samples, int count, bool is_final) -> bool {
        if (count > 0) {
          if (ttfa_ms < 0.0) ttfa_ms = ms_since(wall_t0);
          float_to_pcm16(samples, count, pcm);
          if (is_ndjson) {
            nlohmann::json ev{
                {"type", "chunk"},
                {"chunk_index", chunk_idx++},
                {"samples", count},
                {"sample_rate", sr},
                {"ttfa_ms", ttfa_ms},
                {"is_final", is_final},
                {"pcm16_b64", base64_encode(reinterpret_cast<const std::uint8_t*>(pcm.data()),
                                            pcm.size() * sizeof(std::int16_t))},
            };
            const std::string line = ev.dump() + "\n";
            if (!emit_data(line.data(), line.size())) {
              client_aborted = true;
              return false;
            }
          } else {
            if (!emit_data(reinterpret_cast<const char*>(pcm.data()), pcm.size() * sizeof(std::int16_t))) {
              client_aborted = true;
              return false;
            }
          }
        }
        return true;
      },
      first_chunk_frames, step_chunk_frames);

  if (client_aborted) return;

  srv.renders.fetch_add(1, std::memory_order_relaxed);
  if (!out_path.empty()) {
    h3::qwen3_tts::write_wav_pcm16(out_path, res.wav.data(), res.wav.size(), res.sample_rate);
  }
  if (is_ndjson) {
    const double audio_s = (sr > 0) ? (double(res.wav.size()) / double(sr)) : 0.0;
    const nlohmann::json done{
        {"type", "done"},
        {"ok", true},
        {"out", out_path.string()},
        {"sample_rate", sr},
        {"samples", res.wav.size()},
        {"frames", res.frames},
        {"audio_s", audio_s},
        {"ttfa_ms", ttfa_ms},
        {"prefill_ms", res.prefill_ms},
        {"decode_ms", res.decode_ms},
        {"vocoder_ms", res.vocoder_ms},
        {"total_ms", res.total_ms},
        {"wall_ms", ms_since(wall_t0)},
    };
    const std::string line = done.dump() + "\n";
    (void)emit_data(line.data(), line.size());
  }
}

}  // namespace h3::cli
