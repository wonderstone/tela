#include "qwen3_tts_cli.h"

#include "models/qwen3_tts/qwen3_tts.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace h3::cli {

int run_qwen3_tts(const std::vector<std::string>& args) {
  std::string model_dir;
  std::string text;
  std::string speaker;
  std::string language = "Auto";
  std::string instruct;
  std::string ref_audio;
  std::string ref_text;
  bool xvec_only = false;
  std::string out_path = "qwen3_tts_out.wav";
  bool greedy = false;
  bool streaming_text = false;
  bool stream_audio = false;
  bool warmup = false;
  bool use_cuda_graph = true;
  bool vocoder_tf32 = false;
  h3::qwen3_tts::SamplingOptions sampling;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    auto next_val = [&](const char* flag) -> std::string {
      if (i + 1 >= args.size()) throw std::invalid_argument(std::string("missing value for ") + flag);
      return args[++i];
    };
    if (a == "--model") model_dir = next_val("--model");
    else if (a == "--text") text = next_val("--text");
    else if (a == "--text-file") {
      std::ifstream in(fs::path(next_val("--text-file")), std::ios::binary);
      if (!in) throw std::runtime_error("cannot open --text-file");
      std::ostringstream ss;
      ss << in.rdbuf();
      text = ss.str();
      while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    }
    else if (a == "--speaker") speaker = next_val("--speaker");
    else if (a == "--language") language = next_val("--language");
    else if (a == "--instruct") instruct = next_val("--instruct");
    else if (a == "--ref-audio") ref_audio = next_val("--ref-audio");
    else if (a == "--ref-text") ref_text = next_val("--ref-text");
    else if (a == "--xvec-only") xvec_only = true;
    else if (a == "--instruct-file") {
      std::ifstream in(fs::path(next_val("--instruct-file")), std::ios::binary);
      if (!in) throw std::runtime_error("cannot open --instruct-file");
      std::ostringstream ss;
      ss << in.rdbuf();
      instruct = ss.str();
      while (!instruct.empty() && (instruct.back() == '\n' || instruct.back() == '\r')) instruct.pop_back();
    }
    else if (a == "--out" || a == "-o") out_path = next_val("--out");
    else if (a == "--greedy") greedy = true;
    else if (a == "--streaming-text") streaming_text = true;
    else if (a == "--stream-audio") stream_audio = true;
    else if (a == "--warmup") warmup = true;
    else if (a == "--no-cuda-graph") use_cuda_graph = false;
    else if (a == "--tf32") vocoder_tf32 = true;
    else if (a == "--seed") sampling.seed = std::stoull(next_val("--seed"));
    else if (a == "--temperature") sampling.temperature = std::stof(next_val("--temperature"));
    else if (a == "--top-k") sampling.top_k = std::stoi(next_val("--top-k"));
    else if (a == "--top-p") sampling.top_p = std::stof(next_val("--top-p"));
    else if (a == "--rep-penalty") sampling.repetition_penalty = std::stof(next_val("--rep-penalty"));
    else if (a == "--max-new-tokens") sampling.max_new_tokens = std::stoi(next_val("--max-new-tokens"));
    else throw std::invalid_argument("unknown qwen3-tts flag: " + a);
  }

  if (model_dir.empty()) throw std::invalid_argument("--model is required");
  if (text.empty()) throw std::invalid_argument("--text is required");
  sampling.use_cuda_graph = use_cuda_graph;

  h3::qwen3_tts::LoadOptions lopts;
  lopts.vocoder_tf32 = vocoder_tf32;

  const auto t_load0 = std::chrono::steady_clock::now();
  h3::qwen3_tts::Qwen3TTS engine;
  engine.load(fs::path(model_dir), lopts);
  const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();

  h3::qwen3_tts::GenerateRequest req;
  req.text = text;
  req.speaker = speaker;
  req.language = language;
  req.instruct = instruct;
  if (!ref_audio.empty()) req.ref_audio_path = fs::path(ref_audio);
  req.ref_text = ref_text;
  req.x_vector_only_mode = xvec_only;
  req.non_streaming_mode = !streaming_text;
  req.greedy = greedy;
  req.sampling = sampling;

  auto run_once = [&](const char* label) {
    h3::qwen3_tts::GenerateResult res;
    double ttfa_ms = -1.0;
    if (stream_audio) {
      const auto ts0 = std::chrono::steady_clock::now();
      res = engine.synthesize_streaming(req, [&](const float* /*s*/, int count, bool /*is_final*/) -> bool {
        if (count > 0 && ttfa_ms < 0.0) {
          ttfa_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        }
        return true;
      });
    } else {
      res = engine.synthesize(req);
    }
    const double audio_s = double(res.wav.size()) / double(res.sample_rate);
    const double rtf = (audio_s > 0.0) ? ((res.total_ms / 1000.0) / audio_s) : 0.0;
    std::printf("qwen3-tts [%s] frames=%d samples=%zu audio=%.2fs prefill=%.1fms decode=%.1fms vocoder=%.1fms total=%.1fms rtf=%.3fx",
                label, res.frames, res.wav.size(), audio_s, res.prefill_ms, res.decode_ms, res.vocoder_ms, res.total_ms, rtf);
    if (ttfa_ms >= 0.0) std::printf(" ttfa=%.1fms", ttfa_ms);
    std::printf("\n");
    return res;
  };

  std::printf("qwen3-tts loaded %s in %.1fms (heap=%.1f MiB)\n",
              model_dir.c_str(), load_ms, double(engine.vram_used_bytes()) / (1024.0 * 1024.0));
  h3::qwen3_tts::GenerateResult res = run_once(warmup ? "run1" : "run");
  if (warmup) res = run_once("run2");

  h3::qwen3_tts::write_wav_pcm16(fs::path(out_path), res.wav.data(), res.wav.size(), res.sample_rate);
  std::printf("qwen3-tts wrote %s (%zu samples @ %d Hz)\n", out_path.c_str(), res.wav.size(), res.sample_rate);
  return 0;
}

}  // namespace h3::cli
