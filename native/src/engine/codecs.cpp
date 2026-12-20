#include "engine/codecs.h"
#include "engine/stages.h"

#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "models/text/encoder.h"
#include "models/vae/audio/audio_vae.h"
#include "models/vae/video/image_vae.h"
#include "models/vae/video/vae.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <future>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::engine {
namespace {

std::atomic<int> g_encode_overlap_count{0};
std::atomic<int> g_resident_text_count{0};
std::atomic<std::size_t> g_active_vram_budget{0};
std::atomic<std::size_t> g_overlap_need_bytes{0};

namespace fs = std::filesystem;

struct ResidencyPolicy {
  static constexpr std::size_t k_tight_vram = std::size_t(12) << 30;
  static constexpr std::size_t k_overlap_min_vram = std::size_t(18) << 30;
  static constexpr std::size_t k_overlap_min_free = std::size_t(7680) << 20;
  static constexpr std::size_t k_resident_floor = std::size_t(8) << 30;
  static constexpr std::size_t k_overlap_headroom = std::size_t(512) << 20;
};

bool is_tokenizer_dir(const fs::path& dir) {
  std::error_code ec;
  return !dir.empty() && fs::is_directory(dir, ec) && fs::is_regular_file(dir / "vocab.json", ec);
}

fs::path find_tokenizer(const CodecPaths& paths) {
  if (!paths.tokenizer.empty()) {
    if (!is_tokenizer_dir(paths.tokenizer))
      throw std::runtime_error("tokenizer not found (missing vocab.json): " + paths.tokenizer.string());
    return paths.tokenizer;
  }

  std::vector<fs::path> candidates;
  if (const fs::path dir = os::executable_dir(); !dir.empty()) {
    for (const char* rel : {"assets/qwen2-tokenizer", "../assets/qwen2-tokenizer",
                            "../../assets/qwen2-tokenizer", "../../../assets/qwen2-tokenizer"})
      candidates.push_back(dir / rel);
  }
  if (!paths.models.empty()) candidates.push_back(paths.models / "text_encoders/qwen2-tokenizer");
#ifdef H3_ASSETS_DIR
  candidates.push_back(fs::path(H3_ASSETS_DIR) / "qwen2-tokenizer");
#endif
  for (const fs::path& candidate : candidates)
    if (is_tokenizer_dir(candidate)) return candidate;
  throw std::runtime_error("tokenizer not found: pass --tokenizer <dir> pointing to qwen2-tokenizer");
}

void check_codec_file(const fs::path& file, const char* what) {
  if (!fs::exists(file)) throw std::runtime_error(std::string(what) + " not found: " + file.string());
}

std::vector<h3_picture> checked_sheets(const h3_inputs& in, const Geometry& g, const char* stage) {
  std::vector<h3_picture> pics = input_sheets(in);
  if (pics.size() != g.sheets.size())
    throw std::runtime_error(std::string(stage) + ": sheet count does not match geometry");
  return pics;
}

void ensure_arena(Arena& arena, std::size_t need) {
  if (arena.capacity() < need) arena.resize(need);
}

template <class T, class Fallback>
T await_or_run(std::optional<std::future<T>>& fut, Fallback&& fallback) {
  if (!fut) return fallback();
  T val = fut->get();
  fut.reset();
  return val;
}

template <class T>
void drain_future(std::optional<std::future<T>>& fut) {
  if (!fut) return;
  try { fut->wait(); } catch (...) {}
  fut.reset();
}

}

struct Codecs::Impl {
  CodecPaths paths;
  fs::path tokenizer_dir;
  std::size_t vram_budget = 0;
  bool is_preload_codecs = false;

  mutable std::mutex state_mu;
  cudaStream_t prompt_stream = nullptr;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> text;
  mutable std::unique_ptr<vae::Encoder> video_enc;
  mutable std::unique_ptr<vae::Decoder> video_dec;
  mutable std::unique_ptr<vae::ImageDecoder> image_dec;
  std::unique_ptr<audio_vae::HostModel> audio;
  mutable std::unique_ptr<audio_vae::DecoderHostModel> audio_dec;

  std::optional<std::future<std::vector<std::uint8_t>>> prep_guide_rgb;
  std::optional<std::future<audio_vae::Wave>> prep_sound_wave;

  struct PrefixSheet {
    int width = 0, height = 0;
    std::vector<std::uint8_t> rgb;
    bool operator==(const PrefixSheet&) const = default;
  };
  std::vector<PrefixSheet> prefix_sheets;
  std::vector<std::vector<std::uint8_t>> prefix_vkeep;
  std::string prefix_picture_label;
  std::optional<text_encoder::Prefix> prefix;

  explicit Impl(const CodecPaths& p)
      : paths(p),
        tokenizer_dir(find_tokenizer(p)),
        vram_budget(p.vram_budget.value_or(parse::default_vram_budget_bytes())),
        is_preload_codecs(p.is_preload_codecs.value_or(parse::default_preload_codecs())) {
    if (can_keep_resident()) preload_all();
  }

  ~Impl() {
    set_text(nullptr);
    if (prompt_stream) cudaStreamDestroy(prompt_stream);
  }

  void set_text(std::unique_ptr<text_encoder::Encoder, text_encoder::Close> next) {
    if (bool(text) != bool(next))
      g_resident_text_count.fetch_add(next ? 1 : -1, std::memory_order_acq_rel);
    text = std::move(next);
  }

  cudaStream_t ensure_prompt_stream() {
    std::lock_guard<std::mutex> lock(state_mu);
    if (!prompt_stream) {
      int least = 0, greatest = 0;
      cudaDeviceGetStreamPriorityRange(&least, &greatest);
      CUDA_CHECK(cudaStreamCreateWithPriority(&prompt_stream, cudaStreamNonBlocking, greatest));
    }
    return prompt_stream;
  }

  bool can_keep_resident() const {
    if (!is_preload_codecs || (vram_budget > 0 && vram_budget <= ResidencyPolicy::k_tight_vram)) return false;
    const std::size_t avail = os::host_mem_available_bytes();
    const std::size_t total = os::host_mem_total_bytes();
    if (avail == 0 && total == 0) return true;
    bool any_resident = false;
    {
      std::lock_guard<std::mutex> lock(state_mu);
      any_resident = text || video_enc || video_dec || image_dec || audio || audio_dec;
    }
    const std::size_t min_total = paths.is_text_int4 ? (std::size_t(40) << 30) : (std::size_t(24) << 30);
    const std::size_t min_avail = (!any_resident && paths.is_text_int4) ? (std::size_t(24) << 30) : ResidencyPolicy::k_resident_floor;
    return (total == 0 || total > min_total) && (avail == 0 || avail >= min_avail);
  }

  template <class Ptr, class Loader>
  auto& ensure_slot(Ptr& slot, Loader&& load) const {
    {
      std::lock_guard<std::mutex> lock(state_mu);
      if (slot) return *slot;
    }
    auto loaded = load();
    std::lock_guard<std::mutex> lock(state_mu);
    if (!slot) slot = std::move(loaded);
    return *slot;
  }

  text_encoder::Encoder& ensure_text() {
    {
      std::lock_guard<std::mutex> lock(state_mu);
      if (text) return *text;
    }
    auto loaded = text_encoder::open(
        paths.text_encoder, tokenizer_dir,
        paths.is_text_int4 ? text_encoder::WeightPrecision::int4 : text_encoder::WeightPrecision::int8);
    text_encoder::set_vram_budget(*loaded, vram_budget);
    std::lock_guard<std::mutex> lock(state_mu);
    if (!text) set_text(std::move(loaded));
    return *text;
  }

  vae::Encoder& ensure_video_enc() const {
    return ensure_slot(video_enc, [&] {
      auto loaded = std::make_unique<vae::Encoder>(
          paths.video_vae, paths.is_vae_encode_int8 ? vae::EncodePrecision::int8_levels01 : vae::EncodePrecision::fp16);
      loaded->set_vram_budget(vram_budget);
      return loaded;
    });
  }

  bool use_image_vae(int video_t) const {

    return video_t == 1 && !paths.image_vae.empty();
  }

  vae::Decoder& ensure_video_dec() const {
    return ensure_slot(video_dec, [&] {
      auto loaded = std::make_unique<vae::Decoder>(
          paths.video_vae_decode, paths.is_vae_decode_int4 ? vae::DecodePrecision::int4 : vae::DecodePrecision::int8);
      loaded->set_vram_budget(vram_budget);
      log("video_vae", std::format("loaded ViT3DDecoder file={} prec={}",
                                   paths.video_vae_decode.filename().string(),
                                   paths.is_vae_decode_int4 ? "w4a4" : "int8"));
      return loaded;
    });
  }

  vae::ImageDecoder& ensure_image_dec() const {
    return ensure_slot(image_dec, [&] {
      auto loaded = std::make_unique<vae::ImageDecoder>(paths.image_vae);
      loaded->set_vram_budget(vram_budget);
      log("image_vae", std::format("loaded MiniMaxH3ImageVAE file={} layers={} dim={} heads=16",
                                   paths.image_vae.filename().string(), loaded->num_layers(), loaded->dim()));
      return loaded;
    });
  }

  audio_vae::HostModel& ensure_audio() {
    return ensure_slot(audio, [&] { return std::make_unique<audio_vae::HostModel>(paths.audio_vae, audio_vae::Math::fp32); });
  }

  audio_vae::DecoderHostModel& ensure_audio_dec() const {
    return ensure_slot(audio_dec, [&] { return std::make_unique<audio_vae::DecoderHostModel>(paths.audio_vae, audio_vae::Math::fp32); });
  }

  void release_transient_video_enc() const {
    if (can_keep_resident()) return;
    std::lock_guard<std::mutex> lock(state_mu);
    video_enc.reset();
  }

  void release_transient_audio() {
    if (can_keep_resident()) return;
    std::lock_guard<std::mutex> lock(state_mu);
    audio.reset();
  }

  void release_text_scratch() const {
    if (g_encode_overlap_count.load(std::memory_order_acquire) > 0) return;
    std::lock_guard<std::mutex> lock(state_mu);
    if (text) text_encoder::release_scratch(*text);
  }

  void preload_all() {
    ensure_text();
    ensure_video_enc();
    ensure_video_dec();
    ensure_audio();
  }

  void apply_budget(std::size_t budget, bool preload) {
    vram_budget = budget;
    is_preload_codecs = preload;
    {
      std::lock_guard<std::mutex> lock(state_mu);
      if (text) text_encoder::set_vram_budget(*text, vram_budget);
      if (video_enc) video_enc->set_vram_budget(vram_budget);
      if (video_dec) video_dec->set_vram_budget(vram_budget);
      if (image_dec) image_dec->set_vram_budget(vram_budget);
    }
    if (can_keep_resident()) {
      preload_all();
    } else {
      std::lock_guard<std::mutex> lock(state_mu);
      set_text(nullptr);
      video_enc.reset();
      video_dec.reset();
      image_dec.reset();
      audio.reset();
      audio_dec.reset();
    }
  }
};

bool should_overlap_encode() {

  if (g_resident_text_count.load(std::memory_order_acquire) <= 0) return false;
  if (parse::parse_bool_env("TELA_ENCODE_OVERLAP", "H3_ENCODE_OVERLAP") == false) return false;
  const std::size_t budget = g_active_vram_budget.load(std::memory_order_acquire);
  if (budget > 0 && budget < ResidencyPolicy::k_overlap_min_vram) return false;
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
  const std::size_t need = std::max(ResidencyPolicy::k_overlap_min_free,
                                    g_overlap_need_bytes.load(std::memory_order_acquire));
  return total_b >= ResidencyPolicy::k_overlap_min_vram && free_b >= need;
}

void set_encode_overlap(bool active) {
  if (active) g_encode_overlap_count.fetch_add(1, std::memory_order_acq_rel);
  else g_encode_overlap_count.fetch_sub(1, std::memory_order_acq_rel);
}

Codecs::Codecs(const CodecPaths& paths) {
  check_codec_file(paths.text_encoder, "text encoder");
  check_codec_file(paths.video_vae, "video VAE encoder");
  check_codec_file(paths.video_vae_decode, "video VAE decoder");
  if (!paths.image_vae.empty()) check_codec_file(paths.image_vae, "image VAE");
  check_codec_file(paths.audio_vae, "audio VAE");
  impl_ = std::make_unique<Impl>(paths);
  g_active_vram_budget.store(impl_->vram_budget, std::memory_order_release);
}

Codecs::~Codecs() = default;

void Codecs::configure(std::size_t vram_budget, bool is_preload_codecs) {
  g_active_vram_budget.store(vram_budget, std::memory_order_release);
  impl_->apply_budget(vram_budget, is_preload_codecs);
}

void Codecs::start_prep(const h3_inputs& in, const Geometry& g, bool need_guide, bool need_sound) {
  clear_prep();
  if (need_guide && in.guide && g.guide_frames > 0) {
    impl_->prep_guide_rgb = std::async(std::launch::async, [=, guide = in.guide] {
      return vae::fit_guide(guide, g.guide_frames, in.guide_width, in.guide_height,
                            g.guide_feed_width, g.guide_feed_height, g.guide_width, g.guide_height);
    });
  }
  if (need_sound && in.audio && g.sound_cut > 0) {
    impl_->prep_sound_wave = std::async(std::launch::async, [=, audio = in.audio] {
      return audio_vae::resample(audio, g.sound_cut, in.audio_channels, in.audio_rate);
    });
  }
}

void Codecs::clear_prep() {
  drain_future(impl_->prep_guide_rgb);
  drain_future(impl_->prep_sound_wave);
}

void Codecs::finish_encode() {
  clear_prep();
  impl_->release_text_scratch();
  if (!impl_->can_keep_resident()) {
    std::lock_guard<std::mutex> lock(impl_->state_mu);
    const bool had_text = impl_->text != nullptr;
    impl_->set_text(nullptr);
    impl_->video_enc.reset();
    impl_->audio.reset();
    if (had_text) {
      perf::state().text_evictions.fetch_add(1, std::memory_order_relaxed);
      log("codecs", "evicted text_encoder after encode");
    }
  }
}

GazeSet Codecs::gaze(const h3_inputs& in, const Geometry& g, const CodecOpsdSettings& settings) const {
  const std::vector<h3_picture> pics = checked_sheets(in, g, "gaze");
  std::optional<std::future<Gaze>> guide_fut;
  if (g.guide_frames > 0 && in.guide) {
    guide_fut = std::async(std::launch::async, [&] {
      const std::vector<std::uint8_t> rgb = vae::fit_guide(in.guide, g.guide_frames, in.guide_width, in.guide_height,
                                                           g.guide_feed_width, g.guide_feed_height, g.guide_width, g.guide_height);
      return codec_gaze(rgb.data(), g.guide_frames, g.guide_height, g.guide_width, settings.video_drop, settings.is_vlm_drop);
    });
  }
  GazeSet out;
  out.sheets.reserve(pics.size());
  for (std::size_t i = 0; i < pics.size(); ++i) {
    const int sw = g.sheets[i].width, sh = g.sheets[i].height;
    const std::vector<std::uint8_t> rgb = vae::fit_sheet(pics[i].rgb, pics[i].width, pics[i].height, sw, sh);
    out.sheets.push_back(codec_gaze(rgb.data(), 1, sh, sw, std::nullopt, settings.is_vlm_drop));
  }
  if (guide_fut) out.guide = guide_fut->get();
  return out;
}

Prompt Codecs::encode_prompt(const h3_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream,
                             bool use_prefix_cache, const GazeSet* gazes, bool capture_saliency,
                             std::string_view picture_label) {

  const bool overlapped = g_encode_overlap_count.load(std::memory_order_acquire) > 0;
  if (!overlapped) arena.release();
  cudaStream_t run_stream = overlapped ? impl_->ensure_prompt_stream() : stream;

  const std::vector<h3_picture> pics = checked_sheets(in, g, "encode_prompt");
  std::vector<Impl::PrefixSheet> fitted;
  fitted.reserve(pics.size());
  for (std::size_t i = 0; i < pics.size(); ++i) {
    const int qw = g.sheets[i].vision_width > 0 ? g.sheets[i].vision_width : g.sheets[i].width;
    const int qh = g.sheets[i].vision_height > 0 ? g.sheets[i].vision_height : g.sheets[i].height;
    fitted.push_back({qw, qh, vae::fit_sheet(pics[i].rgb, pics[i].width, pics[i].height, qw, qh)});
  }

  std::vector<std::uint8_t> guide_rgb;
  int sampled_count = 0;
  if (g.guide_frames > 0 && in.guide) {

    const std::size_t raw_frame_bytes = std::size_t(in.guide_height) * in.guide_width * 3;
    std::vector<std::uint8_t> raw_sampled;
    raw_sampled.reserve(std::size_t((g.guide_frames + 11) / 12) * raw_frame_bytes);
    for (int f = 0; f < g.guide_frames; f += 12, ++sampled_count) {
      const std::uint8_t* src = in.guide + std::size_t(f) * raw_frame_bytes;
      raw_sampled.insert(raw_sampled.end(), src, src + raw_frame_bytes);
    }
    guide_rgb = vae::fit_guide(
        raw_sampled.data(), sampled_count, in.guide_width, in.guide_height, g.guide_feed_width, g.guide_feed_height,
        g.guide_width, g.guide_height);
  }

  std::vector<Impl::PrefixSheet> kf_fitted;
  if (in.first_frame != nullptr && in.first_frame_width > 0 && in.first_frame_height > 0 && g.width > 0 && g.height > 0) {
    kf_fitted.push_back(
        {g.width, g.height, vae::fit_sheet(in.first_frame, in.first_frame_width, in.first_frame_height, g.width, g.height)});
  }
  if (in.last_frame != nullptr && in.last_frame_width > 0 && in.last_frame_height > 0 && g.width > 0 && g.height > 0) {
    kf_fitted.push_back(
        {g.width, g.height,
         vae::fit_frames_center_crop(in.last_frame, 1, in.last_frame_width, in.last_frame_height, g.width, g.height)});
  }

  text_encoder::Clip clip;
  clip.prompt = in.prompt;
  clip.keyframes.reserve(kf_fitted.size());
  for (const auto& kf : kf_fitted) clip.keyframes.push_back({kf.rgb.data(), kf.height, kf.width, {}});
  clip.has_soundtrack = (in.audio != nullptr && g.sound_cut > 0);
  clip.capture_saliency = capture_saliency;
  if (sampled_count > 0) {
    const std::size_t fit_frame_bytes = std::size_t(g.guide_height) * g.guide_width * 3;
    clip.guide.reserve(sampled_count);
    for (int i = 0; i < sampled_count; ++i)
      clip.guide.push_back({guide_rgb.data() + std::size_t(i) * fit_frame_bytes, g.guide_height, g.guide_width, {}});
  }

  std::vector<std::vector<std::uint8_t>> cur_vkeep;
  if (gazes) {
    cur_vkeep.reserve(fitted.size());
    for (std::size_t i = 0; i < fitted.size(); ++i)
      cur_vkeep.push_back(sheet_vlm_keep(gazes->sheets[i], fitted[i].height / 32, fitted[i].width / 32));
    if (sampled_count > 0) {
      clip.vision_keep = guide_vlm_keep(gazes->guide, g.guide_frames, g.guide_height / 32, g.guide_width / 32,
                                        (sampled_count + 1) / 2, 24.0, 2.0);
    }
  }

  const bool is_prefix_hit = use_prefix_cache && impl_->prefix && impl_->prefix_sheets == fitted && impl_->prefix_vkeep == cur_vkeep && impl_->prefix_picture_label == picture_label;
  std::optional<text_encoder::Prefix> cached;
  if (is_prefix_hit) {
    cached = std::move(*impl_->prefix);
    impl_->prefix.reset();
  }
  log("text_encoder", std::string("prefix=") + (is_prefix_hit ? "hit" : "miss"));

  std::vector<text_encoder::Picture> sheet_pics;
  sheet_pics.reserve(fitted.size());
  for (std::size_t i = 0; i < fitted.size(); ++i)
    sheet_pics.push_back({fitted[i].rgb.data(), fitted[i].height, fitted[i].width, gazes ? cur_vkeep[i] : std::vector<std::uint8_t>{}});

  text_encoder::Encoder& enc = impl_->ensure_text();
  text_encoder::Batch batch =
      text_encoder::encode(enc, sheet_pics, std::span(&clip, 1), std::move(cached), run_stream, use_prefix_cache, picture_label);
  if (use_prefix_cache) {
    impl_->prefix = std::move(batch.prefix);
    impl_->prefix_sheets = std::move(fitted);
    impl_->prefix_vkeep = std::move(cur_vkeep);
    impl_->prefix_picture_label = std::string(picture_label);
  }

  Prompt out;
  out.states = std::move(batch.prompts[0].states);
  out.tags = std::move(batch.prompts[0].tags);
  if (capture_saliency) {
    out.attn_l24 = std::move(batch.prompts[0].attn_l24);
    out.attn_l40 = std::move(batch.prompts[0].attn_l40);
    out.vision_rows = std::move(batch.prompts[0].vision_rows);
    out.sheet_vision_count = batch.prompts[0].sheet_vision_count;
    out.guide_blocks = (sampled_count + 1) / 2;
  }
  return out;
}

std::vector<Sheet> Codecs::encode_sheets(const h3_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  const std::vector<h3_picture> pics = checked_sheets(in, g, "encode_sheets");
  if (pics.empty()) return {};
  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  std::vector<Sheet> out;
  out.reserve(pics.size());
  for (std::size_t i = 0; i < pics.size(); ++i) {
    const int sw = g.sheets[i].width, sh = g.sheets[i].height;
    const std::vector<std::uint8_t> rgb = vae::fit_sheet(pics[i].rgb, pics[i].width, pics[i].height, sw, sh);
    ensure_arena(arena, enc.scratch_bytes(1, sh, sw));
    std::vector<float> latent = enc.encode_sheet(rgb.data(), sh, sw, arena.at(0), arena.capacity(), stream);
    out.push_back(Sheet{std::move(latent), sh / 16, sw / 16, {}});
  }
  return out;
}

Sheet Codecs::encode_sheet(const h3_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  return encode_sheets(in, g, arena, stream).at(0);
}

Guide Codecs::encode_guide(const h3_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  if (g.guide_frames <= 0 || !in.guide) {
    impl_->prep_guide_rgb.reset();
    return Guide{};
  }
  const std::vector<std::uint8_t> rgb = await_or_run(impl_->prep_guide_rgb, [&] {
    return vae::fit_guide(in.guide, g.guide_frames, in.guide_width, in.guide_height, g.guide_feed_width,
                          g.guide_feed_height, g.guide_width, g.guide_height);
  });
  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  ensure_arena(arena, enc.scratch_bytes(g.guide_frames, g.guide_height, g.guide_width));
  std::size_t latent_elems = 0;
  std::vector<float> latent = enc.encode_guide(rgb.data(), g.guide_frames, g.guide_height, g.guide_width,
                                               arena.at(0), arena.capacity(), stream);
  (void)latent_elems;
  impl_->release_transient_video_enc();
  return Guide{std::move(latent), vae::Encoder::latent_frames(g.guide_frames), g.guide_height / 16, g.guide_width / 16, {}, {}};
}

Guide Codecs::encode_video_frames(std::span<const std::uint8_t> rgb, int frames, int height, int width, Arena& arena,
                                  cudaStream_t stream) {
  if (frames <= 0 || height <= 0 || width <= 0 || height % 16 != 0 || width % 16 != 0)
    throw std::invalid_argument("encode_video_frames: invalid video dimensions");
  if (rgb.size() != std::size_t(frames) * height * width * 3)
    throw std::invalid_argument("encode_video_frames: RGB buffer size mismatch");
  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  ensure_arena(arena, enc.scratch_bytes(frames, height, width));
  std::vector<float> latent = enc.encode_guide(rgb.data(), frames, height, width, arena.at(0), arena.capacity(), stream);
  impl_->release_transient_video_enc();
  return Guide{std::move(latent), vae::Encoder::latent_frames(frames), height / 16, width / 16, {}, {}};
}

Sound Codecs::encode_sound(const h3_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  if (!in.audio || g.sound_cut <= 0) {
    impl_->prep_sound_wave.reset();
    return Sound{};
  }
  const audio_vae::Wave wave = await_or_run(impl_->prep_sound_wave, [&] {
    return audio_vae::resample(in.audio, g.sound_cut, in.audio_channels, in.audio_rate);
  });
  impl_->release_text_scratch();
  audio_vae::HostModel& aud = impl_->ensure_audio();
  const audio_vae::Crop ref_crop{g.reference_offset, g.reference_t}, tgt_crop{0, g.audio_t};
  ensure_arena(arena, audio_vae::scratch_bytes(aud, std::max(ref_crop.steps, tgt_crop.steps)));
  std::vector<std::vector<float>> latents = audio_vae::encode(aud, wave, {ref_crop, tgt_crop}, arena.at(0), stream);
  impl_->release_transient_audio();
  return Sound{std::move(latents[0]), std::move(latents[1]), ref_crop.steps, tgt_crop.steps};
}

Sound Codecs::encode_pcm_audio(std::span<const float> stereo_pcm, int sample_rate, int audio_t, Arena& arena,
                               cudaStream_t stream) {
  if (audio_t <= 0 || stereo_pcm.empty()) return Sound{};
  if (stereo_pcm.size() % 2 != 0) throw std::invalid_argument("encode_pcm_audio: stereo PCM must have even sample count");
  audio_vae::Wave wave;
  const int frames = int(stereo_pcm.size() / 2);
  if (sample_rate == audio_vae::sample_rate) {
    wave.count = frames;
    wave.samples.resize(std::size_t(audio_vae::streams) * frames);
    for (int i = 0; i < frames; ++i) {
      wave.samples[i] = stereo_pcm[2 * std::size_t(i)];
      wave.samples[std::size_t(frames) + i] = stereo_pcm[2 * std::size_t(i) + 1];
    }
  } else {
    wave = audio_vae::resample(stereo_pcm.data(), frames, 2, sample_rate);
  }
  impl_->release_text_scratch();
  audio_vae::HostModel& aud = impl_->ensure_audio();
  const audio_vae::Crop tgt_crop{0, audio_t};
  ensure_arena(arena, audio_vae::scratch_bytes(aud, tgt_crop.steps));
  std::vector<float> latent = audio_vae::encode(aud, wave, tgt_crop, arena.at(0), stream);
  impl_->release_transient_audio();
  return Sound{{}, std::move(latent), 0, tgt_crop.steps};
}

CondVideoEncoded Codecs::encode_cond_video(const h3_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  CondVideoEncoded out;
  const bool has_ff = (in.first_frame != nullptr && in.first_frame_width > 0 && in.first_frame_height > 0);
  const bool has_lf = (in.last_frame != nullptr && in.last_frame_width > 0 && in.last_frame_height > 0);
  const bool has_cv = (g.cond_video_frames > 0 && in.cond_video != nullptr);
  if (!has_ff && !has_lf && !has_cv) return out;
  if (g.width <= 0 || g.height <= 0 || g.width % 16 != 0 || g.height % 16 != 0)
    throw std::runtime_error("encode_cond_video: target dimensions must be positive multiples of 16");

  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  if (has_ff) {
    const std::vector<std::uint8_t> rgb =
        vae::fit_sheet(in.first_frame, in.first_frame_width, in.first_frame_height, g.width, g.height);
    ensure_arena(arena, enc.scratch_bytes(1, g.height, g.width));
    std::vector<float> latent = enc.encode_sheet(rgb.data(), g.height, g.width, arena.at(0), arena.capacity(), stream);
    out.first_frame = CondFrame{std::move(latent), 1, g.height / 16, g.width / 16, 0};
  }
  if (has_cv) {
    const std::vector<std::uint8_t> rgb =
        vae::fit_frames_center_crop(in.cond_video, g.cond_video_frames, in.cond_width, in.cond_height, g.width, g.height);
    ensure_arena(arena, enc.scratch_bytes(g.cond_video_frames, g.height, g.width));
    std::vector<float> latent =
        (g.cond_video_frames == 1)
            ? enc.encode_sheet(rgb.data(), g.height, g.width, arena.at(0), arena.capacity(), stream)
            : enc.encode_guide(rgb.data(), g.cond_video_frames, g.height, g.width, arena.at(0), arena.capacity(), stream);
    out.cond_video = CondFrame{std::move(latent), latent_frames(g.cond_video_frames), g.height / 16, g.width / 16,
                               g.cond_video_frame_idx};
  }
  if (has_lf) {
    const std::vector<std::uint8_t> rgb =
        vae::fit_frames_center_crop(in.last_frame, 1, in.last_frame_width, in.last_frame_height, g.width, g.height);
    ensure_arena(arena, enc.scratch_bytes(1, g.height, g.width));
    std::vector<float> latent = enc.encode_sheet(rgb.data(), g.height, g.width, arena.at(0), arena.capacity(), stream);
    out.last_frame = CondFrame{std::move(latent), 1, g.height / 16, g.width / 16, std::max(0, g.frames - 1)};
  }
  impl_->release_transient_video_enc();
  return out;
}

CondAudioEncoded Codecs::encode_cond_audio(const h3_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  if (!in.cond_audio || g.cond_audio_cut <= 0 || g.cond_audio_t <= 0) return CondAudioEncoded{};
  const audio_vae::Wave wave =
      audio_vae::resample(in.cond_audio, g.cond_audio_cut, in.cond_audio_channels, in.cond_audio_rate);
  impl_->release_text_scratch();
  audio_vae::HostModel& aud = impl_->ensure_audio();
  const audio_vae::Crop crop{0, g.cond_audio_t};
  ensure_arena(arena, audio_vae::scratch_bytes(aud, crop.steps));
  std::vector<float> latent = audio_vae::encode(aud, wave, crop, arena.at(0), stream);
  impl_->release_transient_audio();
  return CondAudioEncoded{std::move(latent), crop.steps};
}

std::size_t Codecs::encode_scratch_bytes(const Geometry& g, bool need_prompt, bool need_sheet, bool need_guide,
                                         bool need_sound, bool need_cond_video, bool need_cond_audio) const {
  std::size_t vae_need = 0;
  if (need_guide && g.guide_frames > 0) {
    vae_need = impl_->ensure_video_enc().scratch_bytes(g.guide_frames, g.guide_height, g.guide_width);
  } else if (need_sheet && !g.sheets.empty()) {
    vae::Encoder& enc = impl_->ensure_video_enc();
    for (const SheetGeometry& s : g.sheets) vae_need = std::max(vae_need, enc.scratch_bytes(1, s.height, s.width));
  }
  if (need_cond_video && g.width > 0 && g.height > 0) {
    vae_need = std::max(vae_need, impl_->ensure_video_enc().scratch_bytes(std::max(1, g.cond_video_frames), g.height, g.width));
  }
  if ((need_sound && g.audio_t > 0) || (need_cond_audio && g.cond_audio_t > 0))
    vae_need = std::max(vae_need, std::size_t(750) << 20);

  std::size_t text_need = 0;
  if (need_prompt) {
    int sheet_vtokens = 0;
    for (const SheetGeometry& s : g.sheets) {
      const int qw = s.vision_width > 0 ? s.vision_width : s.width;
      const int qh = s.vision_height > 0 ? s.vision_height : s.height;
      sheet_vtokens += (qh / 32) * (qw / 32);
    }
    const int sampled = g.guide_frames > 0 ? (g.guide_frames + 11) / 12 : 0;
    const int guide_vtokens = ((sampled + 1) / 2) * (g.guide_height / 32) * (g.guide_width / 32);
    const int kf_vtokens = g.cond_keyframe_count * (g.height / 32) * (g.width / 32);
    const int vision_rows = sheet_vtokens + guide_vtokens + kf_vtokens;
    const int cached_rows = sheet_vtokens > 0 ? sheet_vtokens + 16 : 0;
    const auto prec = impl_->paths.is_text_int4 ? text_encoder::WeightPrecision::int4 : text_encoder::WeightPrecision::int8;
    text_need = text_encoder::estimate_vram_bytes(prec, vision_rows + 160, vision_rows, cached_rows, impl_->vram_budget, true);
  }

  g_overlap_need_bytes.store(
      (need_prompt && vae_need > 0) ? (vae_need + text_need + ResidencyPolicy::k_overlap_headroom) : 0,
      std::memory_order_release);
  return std::max(vae_need, text_need);
}

std::size_t Codecs::stage2_encode_scratch_bytes(int frames, int height, int width, int audio_t) const {
  std::size_t need = impl_->ensure_video_enc().scratch_bytes(frames, height, width);
  if (audio_t > 0) need = std::max(need, std::size_t(750) << 20);
  return need;
}

std::size_t Codecs::guide_scratch_bytes(const Geometry& g) const {
  return encode_scratch_bytes(g, true, !g.sheets.empty(), g.guide_frames > 0, false);
}

std::size_t Codecs::decode_scratch_bytes(int t, int h, int w, int audio_t, AudioMode audio_mode,
                                         bool force_audio_decode) const {
  impl_->release_text_scratch();
  impl_->release_transient_video_enc();
  const std::size_t video_need = impl_->use_image_vae(t)
                                   ? impl_->ensure_image_dec().scratch_bytes(h, w)
                                   : impl_->ensure_video_dec().scratch_bytes(t, h, w);
  return std::max(video_need, audio_decode_scratch_bytes(audio_t, audio_mode, force_audio_decode));
}

std::size_t Codecs::audio_decode_scratch_bytes(int audio_t, AudioMode mode, bool force_audio_decode) const {
  if (audio_t <= 0 || (mode != AudioMode::generate && !force_audio_decode)) return 0;
  return audio_vae::decode_scratch_bytes(impl_->ensure_audio_dec(), audio_t);
}

Decoded Codecs::decode(const model::Result& result, const model::Request& request, const h3_inputs& in,
                       const Geometry& g, Arena& arena, cudaStream_t stream, AudioMode audio_mode,
                       double output_fps, bool decode_video) const {
  const double fps = output_fps > 0.0 ? output_fps : 24.0;
  impl_->release_text_scratch();
  impl_->release_transient_video_enc();
  Decoded out;
  out.fps = fps;
  if (!decode_video) {
    out.frame_count = vae::Decoder::output_frames(request.video_t);
    out.width = request.video_w * 16;
    out.height = request.video_h * 16;
  } else if (!result.dwd_frames.empty()) {
    out.frame_count = result.dwd_frame_count;
    out.width = result.dwd_width;
    out.height = result.dwd_height;
    out.frames = result.dwd_frames;
    out.vae_label = "SolH3DWDHead";
    log("decode", "dwd_head: SolH3DWDHead");
  } else if (impl_->use_image_vae(request.video_t)) {
    vae::ImageDecoder& dec_img = impl_->ensure_image_dec();
    const std::string fname = impl_->paths.image_vae.filename().string();
    out.vae_label = std::format("{} (MiniMaxH3ImageVAE {}L {}d 2D)", fname, dec_img.num_layers(), dec_img.dim());
    log("decode", "image_vae: " + out.vae_label);
    ensure_arena(arena, dec_img.scratch_bytes(request.video_h, request.video_w));
    out.frame_count = 1;
    out.width = request.video_w * 16;
    out.height = request.video_h * 16;
    out.frames = dec_img.decode(result.video.data(), request.video_h, request.video_w,
                                arena.at(0), arena.capacity(), stream);
  } else {
    vae::Decoder& dec_vid = impl_->ensure_video_dec();
    const std::string fname = impl_->paths.video_vae_decode.filename().string();
    const char* prec = impl_->paths.is_vae_decode_int4 ? "w4a4" : "int8";
    out.vae_label = std::format("{} (ViT3DDecoder {})", fname, prec);
    log("decode", "video_vae: " + out.vae_label);
    ensure_arena(arena, dec_vid.scratch_bytes(request.video_t, request.video_h, request.video_w));
    out.frame_count = vae::Decoder::output_frames(request.video_t);
    out.width = request.video_w * 16;
    out.height = request.video_h * 16;
    out.frames = dec_vid.decode(result.video.data(), request.video_t, request.video_h, request.video_w,
                                arena.at(0), arena.capacity(), stream);
  }
  if (audio_mode == AudioMode::none || request.audio_t <= 0) return out;
  const bool partial_forced = is_partial_forced_cond_audio(in, g, audio_mode);
  if (audio_mode == AudioMode::generate || partial_forced) {
    audio_vae::DecoderHostModel& dec = impl_->ensure_audio_dec();
    std::vector<float> z = result.audio;
    if (request.audio_scale != 1.f && request.audio_scale != 0.f) {
      const float inv = 1.f / request.audio_scale;
      for (float& v : z) v *= inv;
    }
    ensure_arena(arena, audio_vae::decode_scratch_bytes(dec, request.audio_t));
    out.audio = audio_vae::decode(dec, z.data(), request.audio_t, arena.at(0), stream);
    out.audio_rate = audio_vae::sample_rate;
    const std::size_t target_samples = std::size_t(std::nearbyint(out.frame_count / fps * audio_vae::sample_rate));
    if (out.audio.size() > target_samples * 2) out.audio.resize(target_samples * 2);
    if (partial_forced) {
      if (in.cond_audio_channels != 1 && in.cond_audio_channels != 2)
        throw std::runtime_error("decode: unsupported audio channel count " + std::to_string(in.cond_audio_channels));
      if (out.audio.size() < target_samples * 2) out.audio.resize(target_samples * 2, 0.f);
      const int locked_max = std::min<int>(int(target_samples), g.cond_audio_t * audio_vae::step_samples);
      int n = 0;
      auto stitch_sample = [&](int idx, float l, float r, int blend, int blend_start) {
        if (idx >= blend_start && blend > 0) {
          const float t = float(idx - blend_start + 1) / float(blend + 1);
          out.audio[2 * std::size_t(idx)] = (1.f - t) * l + t * out.audio[2 * std::size_t(idx)];
          out.audio[2 * std::size_t(idx) + 1] = (1.f - t) * r + t * out.audio[2 * std::size_t(idx) + 1];
        } else {
          out.audio[2 * std::size_t(idx)] = l;
          out.audio[2 * std::size_t(idx) + 1] = r;
        }
      };
      if (in.cond_audio_rate == audio_vae::sample_rate) {
        n = std::min(locked_max, g.cond_audio_cut);
        const int blend = (std::size_t(n) < target_samples) ? std::min(256, n) : 0;
        const int blend_start = n - blend;
        for (int i = 0; i < n; ++i) {
          const float l = in.cond_audio[in.cond_audio_channels == 2 ? 2 * std::size_t(i) : i];
          const float r = in.cond_audio[in.cond_audio_channels == 2 ? 2 * std::size_t(i) + 1 : i];
          stitch_sample(i, l, r, blend, blend_start);
        }
      } else {
        const audio_vae::Wave w =
            audio_vae::resample(in.cond_audio, g.cond_audio_cut, in.cond_audio_channels, in.cond_audio_rate);
        n = std::min(locked_max, w.count);
        const int blend = (std::size_t(n) < target_samples) ? std::min(256, n) : 0;
        const int blend_start = n - blend;
        for (int i = 0; i < n; ++i)
          stitch_sample(i, w.samples[i], w.samples[std::size_t(w.count) + i], blend, blend_start);
      }
    }
    return out;
  }
  const float* forced_pcm = nullptr;
  int forced_cut = 0, forced_rate = 0, forced_channels = 0;
  if (in.audio && g.sound_cut > 0) {
    forced_pcm = in.audio, forced_cut = g.sound_cut, forced_rate = in.audio_rate, forced_channels = in.audio_channels;
  } else if (in.cond_audio && g.cond_audio_cut > 0) {
    forced_pcm = in.cond_audio, forced_cut = g.cond_audio_cut, forced_rate = in.cond_audio_rate, forced_channels = in.cond_audio_channels;
  }
  if (forced_pcm && forced_cut > 0) {
    out.audio_rate = forced_rate;
    const int target_samples = std::max(forced_cut, int(std::nearbyint(out.frame_count / fps * forced_rate)));
    out.audio.assign(std::size_t(target_samples) * 2, 0.f);
    if (forced_channels == 2) {
      std::memcpy(out.audio.data(), forced_pcm, std::size_t(forced_cut) * 2 * sizeof(float));
    } else if (forced_channels == 1) {
      for (int i = 0; i < forced_cut; ++i)
        out.audio[2 * std::size_t(i)] = out.audio[2 * std::size_t(i) + 1] = forced_pcm[i];
    } else {
      throw std::runtime_error("decode: unsupported audio channel count " + std::to_string(forced_channels));
    }
  }
  return out;
}

}
