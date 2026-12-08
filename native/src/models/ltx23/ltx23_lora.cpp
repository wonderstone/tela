#include "models/ltx23/ltx23_lora.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace h3::ltx23 {
namespace {

std::string replace_all_dots_to_underscores(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    if (c == '.') c = '_';
  }
  return out;
}

std::vector<std::string> build_all_canonical_targets(int num_blocks) {
  std::vector<std::string> names = {
      "patchify_proj",
      "proj_out",
      "audio_patchify_proj",
      "audio_proj_out",
      "adaln_single.emb.timestep_embedder.linear_1",
      "adaln_single.emb.timestep_embedder.linear_2",
      "adaln_single.linear",
      "audio_adaln_single.emb.timestep_embedder.linear_1",
      "audio_adaln_single.emb.timestep_embedder.linear_2",
      "audio_adaln_single.linear",
      "prompt_adaln_single.emb.timestep_embedder.linear_1",
      "prompt_adaln_single.emb.timestep_embedder.linear_2",
      "prompt_adaln_single.linear",
      "audio_prompt_adaln_single.emb.timestep_embedder.linear_1",
      "audio_prompt_adaln_single.emb.timestep_embedder.linear_2",
      "audio_prompt_adaln_single.linear",
      "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1",
      "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_2",
      "av_ca_video_scale_shift_adaln_single.linear",
      "av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_1",
      "av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_2",
      "av_ca_audio_scale_shift_adaln_single.linear",
      "av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_1",
      "av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_2",
      "av_ca_a2v_gate_adaln_single.linear",
      "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_1",
      "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_2",
      "av_ca_v2a_gate_adaln_single.linear",
  };
  static constexpr const char* k_attn_modules[] = {"attn1",          "attn2",
                                                   "audio_attn1",    "audio_attn2",
                                                   "audio_to_video_attn", "video_to_audio_attn"};
  static constexpr const char* k_attn_projs[] = {"to_q", "to_k", "to_v", "to_out.0", "to_gate_logits"};
  for (int i = 0; i < num_blocks; ++i) {
    const std::string p = "transformer_blocks." + std::to_string(i) + ".";
    for (const char* m : k_attn_modules) {
      for (const char* pr : k_attn_projs) {
        names.push_back(p + m + "." + pr);
      }
    }
    names.push_back(p + "ff.net.0.proj");
    names.push_back(p + "ff.net.2");
    names.push_back(p + "audio_ff.net.0.proj");
    names.push_back(p + "audio_ff.net.2");
  }
  return names;
}

std::string normalize_module_stem(std::string_view raw_stem,
                                  const std::unordered_map<std::string, std::string>& underscore_map,
                                  const std::unordered_set<std::string>& canonical_set) {
  std::string s(raw_stem);
  for (std::string_view prefix :
       {"model.diffusion_model.", "diffusion_model.", "transformer.", "lora_unet_", "lora_transformer_"}) {
    if (s.starts_with(prefix)) {
      s.erase(0, prefix.size());
      break;
    }
  }
  if (canonical_set.find(s) != canonical_set.end()) return s;
  if (auto it = underscore_map.find(s); it != underscore_map.end()) return it->second;
  const std::string us = replace_all_dots_to_underscores(s);
  if (auto it = underscore_map.find(us); it != underscore_map.end()) return it->second;
  return s;
}

std::size_t tv_numel(const TensorView& tv) {
  std::size_t n = 1;
  for (std::int64_t d : tv.shape) n *= static_cast<std::size_t>(d);
  return n;
}

std::vector<__nv_bfloat16> read_lora_bf16(const Safetensors& st, const std::string& key) {
  const auto& tv = st.at(key);
  const std::size_t count = tv_numel(tv);
  std::vector<__nv_bfloat16> out(count);
  if (tv.dtype == Dtype::bf16) {
    std::memcpy(out.data(), tv.data, count * sizeof(__nv_bfloat16));
  } else {
    std::vector<float> tmp(count);
    read_into(st, key, tmp.data(), count);
    for (std::size_t i = 0; i < count; ++i) out[i] = __float2bfloat16_rn(tmp[i]);
  }
  return out;
}

float read_scalar_or(const Safetensors& st, const std::string& key, float fallback) {
  if (!st.has(key)) return fallback;
  const auto vals = read_as<float>(st, key);
  return vals.empty() ? fallback : vals[0];
}

int parse_metadata_int(const std::unordered_map<std::string, std::string>& meta, std::string_view key,
                       int fallback) {
  const auto it = meta.find(std::string(key));
  if (it == meta.end()) return fallback;
  const std::string& val = it->second;
  if (val.empty()) return fallback;
  // Value may be a bare integer string or JSON number string.
  const auto parsed = nlohmann::json::parse(val, nullptr, false);
  if (parsed.is_number_integer()) return parsed.get<int>();
  if (parsed.is_string()) return std::atoi(parsed.get<std::string>().c_str());
  const int v = std::atoi(val.c_str());
  return v > 0 ? v : fallback;
}

}  // namespace

const std::unordered_map<std::string, std::string>& dit_underscore_to_canonical_map(int num_blocks) {
  static int cached_blocks = 0;
  static std::unordered_map<std::string, std::string> cached_map;
  if (cached_blocks != num_blocks || cached_map.empty()) {
    cached_map.clear();
    const auto all = build_all_canonical_targets(num_blocks);
    cached_map.reserve(all.size() * 2);
    for (const std::string& c : all) {
      cached_map.emplace(replace_all_dots_to_underscores(c), c);
    }
    cached_blocks = num_blocks;
  }
  return cached_map;
}

void LoraHostStack::load(std::span<const LoraSpec> specs, int num_dit_blocks) {
  clear();
  if (specs.empty()) return;

  const auto& us_map = dit_underscore_to_canonical_map(num_dit_blocks);
  std::unordered_set<std::string> canonical_set;
  canonical_set.reserve(us_map.size());
  for (const auto& [_, canon] : us_map) canonical_set.insert(canon);

  for (const LoraSpec& spec : specs) {
    if (spec.path.empty() || spec.strength == 0.0f) continue;
    Safetensors st(spec.path);
    const auto& meta = st.metadata();

    // Parse IC-LoRA spatial downscale metadata (e.g. "reference_downscale_factor": "2").
    const int ds = parse_metadata_int(meta, "reference_downscale_factor", 1);
    if (ds > ref_downscale_factor_) ref_downscale_factor_ = ds;

    // Determine fallback default alpha from metadata if individual .alpha tensors are absent.
    float default_alpha = 0.0f;
    if (auto it = meta.find("lora_alpha"); it != meta.end()) {
      default_alpha = std::strtof(it->second.c_str(), nullptr);
    } else if (auto it2 = meta.find("ss_network_alpha"); it2 != meta.end() && it2->second != "Dynamic") {
      default_alpha = std::strtof(it2->second.c_str(), nullptr);
    }

    struct RawPair {
      std::string a_key;
      std::string b_key;
      std::string alpha_key;
    };
    std::unordered_map<std::string, RawPair> pairs;
    for (const std::string& key : st.names()) {
      auto strip_suffix = [&](std::string_view sfx) -> std::string {
        if (key.size() > sfx.size() && key.ends_with(sfx)) {
          return key.substr(0, key.size() - sfx.size());
        }
        return {};
      };
      if (std::string stem = strip_suffix(".lora_A.weight"); !stem.empty()) {
        pairs[stem].a_key = key;
      } else if (std::string stem2 = strip_suffix(".lora_A.default.weight"); !stem2.empty()) {
        pairs[stem2].a_key = key;
      } else if (std::string stem3 = strip_suffix(".lora_down.weight"); !stem3.empty()) {
        pairs[stem3].a_key = key;
      } else if (std::string stem4 = strip_suffix(".lora_B.weight"); !stem4.empty()) {
        pairs[stem4].b_key = key;
      } else if (std::string stem5 = strip_suffix(".lora_B.default.weight"); !stem5.empty()) {
        pairs[stem5].b_key = key;
      } else if (std::string stem6 = strip_suffix(".lora_up.weight"); !stem6.empty()) {
        pairs[stem6].b_key = key;
      } else if (std::string stem7 = strip_suffix(".alpha"); !stem7.empty()) {
        pairs[stem7].alpha_key = key;
      }
    }

    std::size_t file_matches = 0;
    for (const auto& [stem, rp] : pairs) {
      if (rp.a_key.empty() || rp.b_key.empty()) continue;
      const std::string canonical = normalize_module_stem(stem, us_map, canonical_set);
      if (canonical_set.find(canonical) == canonical_set.end()) continue;

      const auto& tv_a = st.at(rp.a_key);
      const auto& tv_b = st.at(rp.b_key);
      if (tv_a.shape.size() != 2 || tv_b.shape.size() != 2) continue;
      const int rank = static_cast<int>(tv_a.shape[0]);
      const int cols = static_cast<int>(tv_a.shape[1]);
      const int rows = static_cast<int>(tv_b.shape[0]);
      if (rank <= 0 || rows <= 0 || cols <= 0 || static_cast<int>(tv_b.shape[1]) != rank) {
        throw std::runtime_error("ltx23 lora: mismatched A/B dimensions in " + spec.path.string() + " key " + rp.a_key);
      }

      LoadedLoraTensor lt;
      lt.canonical_target = canonical;
      lt.a = read_lora_bf16(st, rp.a_key);
      lt.b = read_lora_bf16(st, rp.b_key);
      lt.rank = rank;
      lt.rows = rows;
      lt.cols = cols;
      lt.alpha = read_scalar_or(st, rp.alpha_key, default_alpha > 0.0f ? default_alpha : static_cast<float>(rank));

      max_rank_ = std::max(max_rank_, rank);
      total_bytes_ += round_up(lt.a.size() * 2u, std::size_t(256)) + round_up(lt.b.size() * 2u, std::size_t(256));
      entries_.push_back(Entry{std::move(lt), spec.strength});
      ++file_matches;
    }
    if (file_matches == 0) {
      throw std::runtime_error("ltx23 lora: zero usable transformer weight pairs in " + spec.path.string());
    }
  }
}

void LoraHostStack::clear() {
  entries_.clear();
  ref_downscale_factor_ = 1;
  max_rank_ = 0;
  total_bytes_ = 0;
}

void LoraDeviceStack::upload(const LoraHostStack& host, cudaStream_t stream) {
  clear();
  if (host.empty() || host.total_device_bytes() == 0) return;

  max_rank_ = host.max_rank();
  arena_.resize(host.total_device_bytes() + 4096u);
  std::byte* ptr = arena_.at(0);
  auto push_vec = [&](const std::vector<__nv_bfloat16>& vec) -> const __nv_bfloat16* {
    auto* dst = reinterpret_cast<__nv_bfloat16*>(ptr);
    CUDA_CHECK(cudaMemcpyAsync(dst, vec.data(), vec.size() * 2u, cudaMemcpyHostToDevice, stream));
    ptr += round_up(vec.size() * 2u, std::size_t(256));
    return dst;
  };

  for (const auto& entry : host.entries_) {
    const auto& lt = entry.tensor;
    const __nv_bfloat16* d_a = push_vec(lt.a);
    const __nv_bfloat16* d_b = push_vec(lt.b);
    const float eff_scale = entry.strength * (lt.alpha / static_cast<float>(lt.rank));
    by_target_[lt.canonical_target].push_back(ops::LoraDelta{d_a, d_b, lt.rank, lt.rows, lt.cols, eff_scale});
  }
  gpu::sync_setup(stream);
}

void LoraDeviceStack::clear() {
  by_target_.clear();
  arena_.release();
  max_rank_ = 0;
}

std::span<const ops::LoraDelta> LoraDeviceStack::deltas_for(const std::string& canonical_target) const noexcept {
  const auto it = by_target_.find(canonical_target);
  if (it == by_target_.end()) return {};
  return it->second;
}

}  // namespace h3::ltx23
