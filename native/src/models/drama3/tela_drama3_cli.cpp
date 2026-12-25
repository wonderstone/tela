#include "models/drama3/drama3_e2e.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
  std::cerr
      << "Usage:\n"
      << "  " << prog << " --model <drama-3.gguf> --mmproj <mmproj-drama-3.gguf> --inspect\n"
      << "  " << prog << " --model <drama-3.gguf> --mmproj <mmproj-drama-3.gguf>"
      << " --prompt <text|@file> -o <out.wav> [--device auto|cuda|cpu] [--threads N]"
      << " [--expert-cache-mb N] [--seed N] [--max-frames N] [--min-frames N]"
      << " [--temperature F] [--top-p F] [--top-k N] [--dump-diagnostics <json>]\n"
      << "\nPolicy: strict text-only TTS per fish-audio-community-license (no voice cloning).\n";
}

std::string load_prompt_arg(const std::string& arg, std::filesystem::path* out_prompt_file) {
  if (arg.empty()) {
    throw std::invalid_argument("--prompt must not be empty");
  }
  if (arg[0] != '@') {
    if (out_prompt_file) out_prompt_file->clear();
    return arg;
  }
  const std::filesystem::path p(arg.substr(1));
  if (out_prompt_file) *out_prompt_file = p;
  std::ifstream in(p, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open prompt file: " + p.string());
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  in.close();
  std::string text = ss.str();
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
    text.pop_back();
  }
  if (text.empty()) {
    throw std::invalid_argument("prompt file is empty: " + p.string());
  }
  return text;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::filesystem::path model_path;
    std::filesystem::path mmproj_path;
    std::filesystem::path out_wav_path;
    std::string prompt_raw;
    bool inspect_only = false;
    h3::drama3::Drama3EngineOptions engine_opts{};
    h3::drama3::Drama3SynthOptions opts{};

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto need_val = [&](const char* flag) -> std::string {
        if (i + 1 >= argc) {
          throw std::invalid_argument(std::string("missing value for ") + flag);
        }
        return std::string(argv[++i]);
      };

      if (arg == "--help" || arg == "-h") {
        print_usage(argv[0]);
        return 0;
      } else if (arg == "--model") {
        model_path = need_val("--model");
      } else if (arg == "--mmproj") {
        mmproj_path = need_val("--mmproj");
      } else if (arg == "--inspect") {
        inspect_only = true;
      } else if (arg == "--prompt") {
        prompt_raw = need_val("--prompt");
      } else if (arg == "-o" || arg == "--output") {
        out_wav_path = need_val("-o");
      } else if (arg == "--device") {
        const auto dev = h3::drama3::parse_drama3_device(need_val("--device"));
        engine_opts.device = dev;
        opts.device = dev;
      } else if (arg == "--threads") {
        const int th = std::stoi(need_val("--threads"));
        if (th < 0) {
          throw std::invalid_argument("--threads must be >= 0");
        }
        engine_opts.threads = th;
        opts.threads = th;
      } else if (arg == "--expert-cache-mb") {
        const long long mb = std::stoll(need_val("--expert-cache-mb"));
        if (mb < 0) {
          throw std::invalid_argument("--expert-cache-mb must be >= 0");
        }
        engine_opts.expert_cache_budget_bytes = static_cast<std::size_t>(mb) << 20;
      } else if (arg == "--seed") {
        opts.seed = std::stoull(need_val("--seed"));
      } else if (arg == "--max-frames") {
        opts.max_frames = std::stoi(need_val("--max-frames"));
      } else if (arg == "--min-frames") {
        opts.min_frames = std::stoi(need_val("--min-frames"));
      } else if (arg == "--temperature") {
        opts.temperature = std::stof(need_val("--temperature"));
      } else if (arg == "--top-p") {
        opts.top_p = std::stof(need_val("--top-p"));
      } else if (arg == "--top-k") {
        opts.top_k = std::stoi(need_val("--top-k"));
      } else if (arg == "--dump-diagnostics") {
        opts.dump_diagnostics_path = need_val("--dump-diagnostics");
      } else if (arg == "--ref-audio" || arg == "--voice" || arg == "--speaker-wav" ||
                 arg == "--reference-audio") {
        throw std::invalid_argument(
            "voice cloning / reference audio is strictly disabled per fish-audio-community-license");
      } else {
        throw std::invalid_argument("unknown argument: " + arg);
      }
    }

    if (model_path.empty() || mmproj_path.empty()) {
      print_usage(argv[0]);
      return 2;
    }

    if (inspect_only) {
      const auto audit = h3::drama3::Drama3Engine::inspect_checkpoints(model_path, mmproj_path);
      std::cout << h3::drama3::audit_to_json(audit);
      return 0;
    }

    if (prompt_raw.empty() || out_wav_path.empty()) {
      throw std::invalid_argument("synthesis requires both --prompt and -o <out.wav>");
    }

    std::filesystem::path prompt_file_path;
    const std::string prompt = load_prompt_arg(prompt_raw, &prompt_file_path);
    std::vector<std::filesystem::path> protected_inputs = {model_path, mmproj_path};
    if (!prompt_file_path.empty()) {
      protected_inputs.push_back(prompt_file_path);
    }
    h3::drama3::reject_output_overwriting_inputs(out_wav_path, protected_inputs);
    if (!opts.dump_diagnostics_path.empty()) {
      std::vector<std::filesystem::path> diag_protected = protected_inputs;
      diag_protected.push_back(out_wav_path);
      h3::drama3::reject_output_overwriting_inputs(opts.dump_diagnostics_path, diag_protected);
    }

    h3::drama3::Drama3Engine engine(model_path, mmproj_path, engine_opts);
    const auto res = engine.synthesize_wav(prompt, out_wav_path, opts);
    std::printf(
        "tela_drama3_cli: wrote %s (backend=%s, threads=%d, sample_rate=%d Hz, channels=%d, "
        "frames=%d, eos=%s, samples=%zu, prompt_tokens=%d, rms=%.6f, "
        "prefill_ms=%.2f, decode_ms=%.2f, dac_ms=%.2f, total_ms=%.2f, tok_per_s=%.2f, "
        "vram_used_mb=%.1f, expert_cache_hit_rate=%.4f)\n",
        res.out_wav_path.c_str(), res.backend.c_str(), res.threads_used, res.sample_rate_hz,
        res.channels, res.frames_generated, res.stopped_by_eos ? "true" : "false", res.pcm_samples,
        res.prompt_tokens, res.rms_level, res.prefill_ms, res.decode_ms, res.dac_ms, res.total_ms,
        res.tok_per_s, res.vram_used_mb, res.expert_cache_hit_rate);
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "tela_drama3_cli ERROR: %s\n", ex.what());
    return 1;
  }
}
