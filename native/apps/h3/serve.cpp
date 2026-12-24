#include "serve.h"

#include "engine/options.h"
#include "peer_yield.h"

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <cerrno>
#include <csignal>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace h3::cli {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr std::size_t k_max_headers = 64u << 10, k_max_body = 16u << 20;
constexpr int k_max_workers = 64, k_io_deadline_s = 30, k_recv_poll_s = 2;

#ifdef _WIN32
using Socket = SOCKET;
constexpr Socket k_invalid_sock = INVALID_SOCKET;
void close_sock(Socket s) { if (s != k_invalid_sock) ::closesocket(s); }
void set_sock_timeout(Socket s, int opt, int sec) {
  const DWORD ms = static_cast<DWORD>(sec) * 1000u;
  ::setsockopt(s, SOL_SOCKET, opt, reinterpret_cast<const char*>(&ms), sizeof(ms));
}
bool sock_retryable() { const int e = ::WSAGetLastError(); return e == WSAEINTR || e == WSAETIMEDOUT || e == WSAEWOULDBLOCK; }
bool sock_eintr() { return ::WSAGetLastError() == WSAEINTR; }
std::string sock_err() { return "WSA error " + std::to_string(::WSAGetLastError()); }
std::ptrdiff_t sock_send(Socket s, const char* p, std::size_t n) { return ::send(s, p, int(std::min<std::size_t>(n, 1u << 20)), 0); }
std::ptrdiff_t sock_recv(Socket s, char* p, std::size_t n) { return ::recv(s, p, int(n), 0); }
void set_nonblocking(Socket s, bool on) { u_long mode = on ? 1u : 0u; ::ioctlsocket(s, FIONBIO, &mode); }
bool connect_pending() { const int e = ::WSAGetLastError(); return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS; }
std::atomic<bool> g_stop{false};
BOOL WINAPI win_ctrl(DWORD c) { if (c <= CTRL_CLOSE_EVENT) { g_stop.store(true, std::memory_order_release); return TRUE; } return FALSE; }
struct WsaGuard {
  WsaGuard() { WSADATA w{}; if (::WSAStartup(MAKEWORD(2, 2), &w) != 0) throw std::runtime_error("serve: WSAStartup failed"); }
  ~WsaGuard() { ::WSACleanup(); }
};
bool stop_requested() { return g_stop.load(std::memory_order_acquire); }
#else
using Socket = int;
constexpr Socket k_invalid_sock = -1;
void close_sock(Socket s) { if (s >= 0) ::close(s); }
void set_sock_timeout(Socket s, int opt, int sec) {
  timeval tv{.tv_sec = sec, .tv_usec = 0};
  ::setsockopt(s, SOL_SOCKET, opt, &tv, sizeof(tv));
}
bool sock_retryable() { return errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK; }
bool sock_eintr() { return errno == EINTR; }
std::string sock_err() { return std::strerror(errno); }
std::ptrdiff_t sock_send(Socket s, const char* p, std::size_t n) { return ::send(s, p, n, MSG_NOSIGNAL); }
std::ptrdiff_t sock_recv(Socket s, char* p, std::size_t n) { return ::recv(s, p, n, 0); }
void set_nonblocking(Socket s, bool on) {
  const int flags = ::fcntl(s, F_GETFL, 0);
  ::fcntl(s, F_SETFL, on ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK));
}
bool connect_pending() { return errno == EINPROGRESS; }
volatile std::sig_atomic_t g_stop = 0;
void handle_signal(int) { g_stop = 1; }
bool stop_requested() { return g_stop != 0; }
#endif

struct BadRequestError : std::runtime_error { using std::runtime_error::runtime_error; };

struct SocketGuard {
  Socket fd = k_invalid_sock;
  explicit SocketGuard(Socket f) : fd(f) {}
  ~SocketGuard() { close_sock(fd); }
  SocketGuard(const SocketGuard&) = delete;
  SocketGuard& operator=(const SocketGuard&) = delete;
};

double since_ms(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

bool send_all_bytes(Socket fd, const char* p, std::size_t left) {
  while (left > 0) {
    const std::ptrdiff_t n = sock_send(fd, p, left);
    if (n < 0 && sock_eintr()) continue;
    if (n <= 0) return false;
    p += n;
    left -= std::size_t(n);
  }
  return true;
}

void send_json(Socket fd, int status, const char* reason, const nlohmann::json& body) {
  const std::string payload = body.dump();
  const std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + reason +
                           "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(payload.size()) +
                           "\r\nConnection: close\r\n\r\n" + payload;
  (void)send_all_bytes(fd, resp.data(), resp.size());
}

std::ptrdiff_t recv_bounded(Socket fd, char* chunk, std::size_t want, Clock::time_point deadline) {
  while (true) {
    if (stop_requested()) throw std::runtime_error("server shutting down");
    if (Clock::now() >= deadline) throw std::runtime_error("HTTP request timed out");
    const std::ptrdiff_t n = sock_recv(fd, chunk, want);
    if (n < 0 && sock_retryable()) continue;
    return n;
  }
}

HttpRequest read_http(Socket fd) {
  const auto deadline = Clock::now() + std::chrono::seconds(k_io_deadline_s);
  std::string buf;
  buf.reserve(4096);
  char chunk[4096];
  std::size_t hdr_end = std::string::npos;
  while (hdr_end == std::string::npos) {
    const std::ptrdiff_t n = recv_bounded(fd, chunk, sizeof chunk, deadline);
    if (n <= 0) throw std::runtime_error("client closed connection before headers completed");
    buf.append(chunk, std::size_t(n));
    hdr_end = buf.find("\r\n\r\n");
    if (buf.size() > k_max_headers && hdr_end == std::string::npos) throw std::runtime_error("HTTP headers too large");
  }
  HttpRequest req = parse_http_request(buf);
  if (req.method == "POST" && req.path != "/free" && req.path != "/yield" && req.path != "/v1/qwen21/unload" &&
      req.path != "/v1/longcat/unload" && req.path != "/v1/qwen3tts/unload" && req.path != "/v1/acestep/unload" && req.path != "/v1/music3/unload" && req.path != "/v1/acemusic/unload" && req.path != "/v1/diffrhythm2/unload" && req.path != "/v1/soulxsinger/unload" && req.path != "/v1/soulxsinger/load" && req.path != "/v1/songgen/unload" && req.path != "/v1/yue2/unload" && !req.has_content_length)
    throw std::runtime_error("POST request requires Content-Length header");
  if (req.content_length > k_max_body) throw std::runtime_error("HTTP body exceeds 16 MiB limit");
  while (req.body.size() < req.content_length) {
    const std::ptrdiff_t n = recv_bounded(fd, chunk, std::min(sizeof chunk, req.content_length - req.body.size()), deadline);
    if (n <= 0) throw std::runtime_error("client closed connection before body completed");
    req.body.append(chunk, std::size_t(n));
  }
  if (req.has_content_length && req.body.size() > req.content_length) req.body.resize(req.content_length);
  return req;
}

struct ServerState {
  h3_engine* engine = nullptr;
  int device = 0;
  bool preload_codecs = true;
  std::string gpu_name;
  std::vector<std::string> base_options, last_options;
  std::mutex render_mu;
  std::atomic<std::uint64_t> renders{0};
  std::unique_ptr<Qwen21Server, Qwen21ServerDeleter> qwen21_srv;
  std::unique_ptr<LongCatServer, LongCatServerDeleter> longcat_srv;
  std::unique_ptr<Qwen3TtsServer, Qwen3TtsServerDeleter> qwen3tts_srv;
  std::unique_ptr<AceStepServer, AceStepServerDeleter> acestep_srv;
  std::unique_ptr<Music3Server, Music3ServerDeleter> music3_srv;
  std::unique_ptr<AceMusicServer, AceMusicServerDeleter> acemusic_srv;
  std::unique_ptr<Diffrhythm2Server, Diffrhythm2ServerDeleter> diffrhythm2_srv;
  std::unique_ptr<SoulXSingerServer, SoulXSingerServerDeleter> soulxsinger_srv;
  std::unique_ptr<SonggenServer, SonggenServerDeleter> songgen_srv;
  std::unique_ptr<YuE2Server, YuE2ServerDeleter> yue2_srv;
};

std::pair<std::uint64_t, std::uint64_t> vram_mb(int device) {
  std::size_t free_b = 0, total_b = 0;
  (void)cudaSetDevice(device);
  (void)cudaMemGetInfo(&free_b, &total_b);
  return {std::uint64_t(free_b >> 20), std::uint64_t(total_b >> 20)};
}

struct ParsedRefs {
  std::vector<SheetRef> sheets;
  fs::path guide, audio;
  std::vector<std::string> extra_options;
};

ParsedRefs parse_refs(const std::vector<std::string>& refs) {
  ParsedRefs out;
  for (const std::string& spec : refs) {
    const ParsedRef ref = parse_ref_spec(spec);
    if (ref.kind == RefKind::image) out.sheets.push_back({ref.path, ref.mp});
    else if (ref.kind == RefKind::video) {
      if (!out.guide.empty()) throw std::runtime_error("POST /render accepts one guide video per request");
      out.guide = ref.path;
      if (!ref.guide_mp_text.empty()) out.extra_options.push_back("guide_megapixels=" + ref.guide_mp_text);
    } else out.audio = ref.path;
  }
  return out;
}

nlohmann::json execute_render(ServerState& st, const RenderJob& job) {
  const auto wall_t0 = Clock::now();
  ParsedRefs refs;
  std::vector<std::string> eff_options = st.base_options;
  int width = job.width, height = job.height;
  const fs::path out_path(job.out);
  const int frames = (job.frames == 0 && is_image_output_ext(out_path)) ? 1 : job.frames;
  try {
    refs = parse_refs(job.refs);
    eff_options.insert(eff_options.end(), refs.extra_options.begin(), refs.extra_options.end());
    if (!job.size.empty()) apply_size_spec(job.size, width, height, eff_options, "size");
    if ((width != 0 || height != 0) && (width <= 0 || height <= 0 || width % 32 != 0 || height % 32 != 0))
      throw std::runtime_error("width and height must both be positive multiples of 32");
    if (!job.audio.empty()) eff_options.push_back("audio=" + job.audio);
    eff_options.insert(eff_options.end(), job.options.begin(), job.options.end());
    std::vector<std::string_view> views(eff_options.begin(), eff_options.end());
    (void)engine::parse(views);
  } catch (const std::exception& e) {
    throw BadRequestError(e.what());
  }

  const auto io_in_t0 = Clock::now();
  std::vector<engine::Picture> sheet_imgs;
  std::vector<h3_picture> sheet_views;
  sheet_imgs.reserve(refs.sheets.size()), sheet_views.reserve(refs.sheets.size());
  for (const SheetRef& s : refs.sheets) sheet_imgs.push_back(engine::read_picture(s.path));
  for (std::size_t i = 0; i < refs.sheets.size(); ++i)
    sheet_views.push_back({sheet_imgs[i].rgb.data(), sheet_imgs[i].width, sheet_imgs[i].height, refs.sheets[i].mp});
  int max_clip_frames = 0;
  if (frames > 0) {
    max_clip_frames = std::max(5, frames);
    while (max_clip_frames % 17 != 5) ++max_clip_frames;
  }
  const engine::Clip clip = refs.guide.empty() ? engine::Clip{} : engine::read_clip(refs.guide, max_clip_frames);
  const engine::Pcm sound = refs.audio.empty() ? engine::Pcm{} : engine::read_pcm(refs.audio);
  const engine::Picture first_frame = job.first_frame.empty() ? engine::Picture{} : engine::read_picture(job.first_frame);
  const engine::Picture last_frame = job.last_frame.empty() ? engine::Picture{} : engine::read_picture(job.last_frame);
  const auto snap_cond = [](int n) { return (n < 5) ? 1 : ((n - 5) / 17) * 17 + 5; };
  const int eff_cond = (job.cond_tail && job.cond_frames > 0) ? snap_cond(job.cond_frames) : job.cond_frames;
  const int cond_limit = eff_cond > 0 ? eff_cond : max_clip_frames;
  const engine::Clip cond_video =
      job.cond_video.empty() ? engine::Clip{} : engine::read_clip(job.cond_video, cond_limit, job.cond_tail);
  if (eff_cond > 0 && cond_video.count < eff_cond)
    throw BadRequestError("cond_video has only " + std::to_string(cond_video.count) + " frames, need " +
                          std::to_string(eff_cond));
  const engine::Pcm cond_audio = job.cond_audio.empty() ? engine::Pcm{} : engine::read_pcm(job.cond_audio);
  const double io_in_ms = since_ms(io_in_t0);

  const h3_inputs inputs = build_inputs(clip, sheet_views, job.prompt, !refs.audio.empty(), sound,
                                        width, height, frames, job.seed, job.prompt_neg, job.cfg,
                                        job.first_frame.empty() ? nullptr : &first_frame,
                                        job.last_frame.empty() ? nullptr : &last_frame,
                                        job.cond_video.empty() ? nullptr : &cond_video,
                                        job.cond_frame_idx,
                                        job.cond_audio.empty() ? nullptr : &cond_audio);

  OwnedOutput owned;
  double dit_ms = 0;
  {
    std::lock_guard<std::mutex> lock(st.render_mu);
    if (eff_options != st.last_options) {
      std::vector<const char*> ptrs = {"reset=on"};
      ptrs.reserve(eff_options.size() + 1);
      for (const std::string& o : eff_options) ptrs.push_back(o.c_str());
      if (h3_set(st.engine, ptrs.data(), int(ptrs.size()))) {
        st.last_options.clear();
        throw std::runtime_error(h3_error(st.engine));
      }
      st.last_options = eff_options;
    }
    h3_outputs out{};
    if (h3_render(st.engine, &inputs, &out)) throw std::runtime_error(h3_error(st.engine));
    if (out.step_ms && out.steps > 0) dit_ms = std::accumulate(out.step_ms, out.step_ms + out.steps, 0.0);
    owned = copy_output(out);
    st.renders.fetch_add(1, std::memory_order_relaxed);
  }

  const auto io_out_t0 = Clock::now();
  if (out_path.has_parent_path()) fs::create_directories(out_path.parent_path());
  const h3_outputs v = owned.view();
  write_output_media(v, out_path);
  return {{"ok", true}, {"out", job.out}, {"wall_ms", since_ms(wall_t0)}, {"dit_ms", dit_ms},
          {"encode_ms", v.encode_ms}, {"pack_ms", v.pack_ms}, {"restore_ms", v.restore_ms},
          {"sample_ms", v.sample_ms}, {"decode_ms", v.decode_ms}, {"io_ms", io_in_ms + since_ms(io_out_t0)},
          {"cache_hit", v.is_cache_hit != 0}, {"frames", v.frame_count}, {"width", v.width},
          {"height", v.height}, {"audio_samples", v.audio_samples}, {"audio_rate", v.audio_rate}};
}

void handle_client(Socket client_fd, ServerState& st) {
  SocketGuard fd_guard{client_fd};
  set_sock_timeout(client_fd, SO_RCVTIMEO, k_recv_poll_s);
  set_sock_timeout(client_fd, SO_SNDTIMEO, k_io_deadline_s);
  try {
    const HttpRequest req = read_http(client_fd);
    if (st.longcat_srv) {
      if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/longcat/health")) {
        send_json(client_fd, 200, "OK", longcat_health(*st.longcat_srv, st.device, st.gpu_name));
      } else if (req.method == "POST" && (req.path == "/free" || req.path == "/v1/longcat/unload")) {
        send_json(client_fd, 200, "OK", longcat_unload(*st.longcat_srv, st.device));
      } else if (req.method == "POST" && req.path == "/v1/longcat/generate") {
        try { send_json(client_fd, 200, "OK", longcat_generate(*st.longcat_srv, req.body, st.device)); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else {
        send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "unknown longcat endpoint"}});
      }
      return;
    } else if (st.qwen21_srv) {
      if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/qwen21/health")) {
        send_json(client_fd, 200, "OK", qwen21_health(*st.qwen21_srv, st.device, st.gpu_name));
      } else if (req.method == "POST" && (req.path == "/free" || req.path == "/v1/qwen21/unload")) {
        send_json(client_fd, 200, "OK", qwen21_unload(*st.qwen21_srv, st.device));
      } else if (req.method == "POST" && req.path == "/v1/qwen21/generate") {
        try { send_json(client_fd, 200, "OK", qwen21_generate(*st.qwen21_srv, req.body, st.device)); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else {
        send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "not found"}});
      }
      return;
    } else if (st.qwen3tts_srv) {
      if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/qwen3tts/health")) {
        send_json(client_fd, 200, "OK", qwen3tts_health(*st.qwen3tts_srv, st.device, st.gpu_name));
      } else if (req.method == "GET" && req.path == "/v1/qwen3tts/voices") {
        send_json(client_fd, 200, "OK", qwen3tts_voices(*st.qwen3tts_srv));
      } else if (req.method == "POST" && (req.path == "/free" || req.path == "/v1/qwen3tts/unload")) {
        send_json(client_fd, 200, "OK", qwen3tts_unload(*st.qwen3tts_srv, st.device));
      } else if (req.method == "POST" && req.path == "/v1/qwen3tts/load") {
        try { send_json(client_fd, 200, "OK", qwen3tts_load(*st.qwen3tts_srv, req.body, st.device)); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else if (req.method == "POST" && req.path == "/v1/qwen3tts/synthesize") {
        try { send_json(client_fd, 200, "OK", qwen3tts_synthesize(*st.qwen3tts_srv, req.body, st.device)); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else if (req.method == "POST" && req.path == "/v1/qwen3tts/stream") {
        bool sent_headers = false;
        try {
          qwen3tts_stream(
              *st.qwen3tts_srv, req.body, st.device,
              [&](const std::string& content_type) {
                sent_headers = true;
                const std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: " + content_type +
                                        "\r\nTransfer-Encoding: chunked\r\nX-Audio-Sample-Rate: 24000"
                                        "\r\nConnection: close\r\n\r\n";
                (void)send_all_bytes(client_fd, hdr.data(), hdr.size());
              },
              [&](const char* data, std::size_t bytes) {
                if (bytes == 0) return true;
                char hex[32];
                const int hlen = std::snprintf(hex, sizeof(hex), "%zx\r\n", bytes);
                if (!send_all_bytes(client_fd, hex, static_cast<std::size_t>(hlen))) return false;
                if (!send_all_bytes(client_fd, data, bytes)) return false;
                return send_all_bytes(client_fd, "\r\n", 2);
              });
          if (sent_headers) (void)send_all_bytes(client_fd, "0\r\n\r\n", 5);
        } catch (const nlohmann::json::exception& e) {
          if (!sent_headers) send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}});
        } catch (const std::invalid_argument& e) {
          if (!sent_headers) send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}});
        } catch (const std::exception& e) {
          if (!sent_headers) send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}});
        }
      } else {
        send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "unknown qwen3tts endpoint"}});
      }
      return;
    } else if (st.acestep_srv) {
      if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/acestep/health")) {
        send_json(client_fd, 200, "OK", acestep_health(*st.acestep_srv, st.device, st.gpu_name));
      } else if (req.method == "POST" && (req.path == "/free" || req.path == "/v1/acestep/unload")) {
        send_json(client_fd, 200, "OK", acestep_unload(*st.acestep_srv, st.device));
      } else if (req.method == "POST" && req.path == "/v1/acestep/load") {
        try { send_json(client_fd, 200, "OK", acestep_load(*st.acestep_srv, req.body, st.device)); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else if (req.method == "POST" && req.path == "/v1/acestep/generate") {
        try { send_json(client_fd, 200, "OK", acestep_generate(*st.acestep_srv, req.body, st.device)); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else {
        send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "unknown acestep endpoint"}});
      }
      return;
    } else if (st.music3_srv) {
      if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/music3/health")) {
        send_json(client_fd, 200, "OK", music3_health(*st.music3_srv, st.device, st.gpu_name));
      } else if (req.method == "POST" && (req.path == "/free" || req.path == "/v1/music3/unload")) {
        send_json(client_fd, 200, "OK", music3_unload(*st.music3_srv, st.device));
      } else if (req.method == "POST" && req.path == "/v1/music3/load") {
        try { send_json(client_fd, 200, "OK", music3_load(*st.music3_srv, req.body, st.device)); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else if (req.method == "POST" && req.path == "/v1/music3/generate") {
        try { send_json(client_fd, 200, "OK", music3_generate(*st.music3_srv, req.body, st.device)); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else {
        send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "unknown music3 endpoint"}});
      }
      return;
    } else if (st.acemusic_srv) {
      if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/acemusic/health")) {
        send_json(client_fd, 200, "OK", acemusic_health(*st.acemusic_srv, st.device, st.gpu_name));
      } else if (req.method == "POST" && (req.path == "/free" || req.path == "/v1/acemusic/unload")) {
        send_json(client_fd, 200, "OK", acemusic_unload(*st.acemusic_srv, st.device));
      } else if (req.method == "POST" && req.path == "/v1/acemusic/load") {
        try { send_json(client_fd, 200, "OK", acemusic_load(*st.acemusic_srv, st.device)); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else if (req.method == "POST" && (req.path == "/generate" || req.path == "/v1/acemusic/generate")) {
        try { send_json(client_fd, 200, "OK", acemusic_generate(*st.acemusic_srv, req.body, st.device)); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else {
        send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "unknown acemusic endpoint"}});
      }
      return;
    } else if (st.diffrhythm2_srv) {
      Diffrhythm2Server& dr2_srv = *st.diffrhythm2_srv;
      const auto reply = [&](auto&& call) {
        try { send_json(client_fd, 200, "OK", call()); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      };
      if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/diffrhythm2/health")) {
        reply([&] { return diffrhythm2_health(dr2_srv, st.gpu_name); });
      } else if (req.method == "POST" && (req.path == "/yield" || req.path == "/free" || req.path == "/v1/diffrhythm2/unload")) {
        reply([&] { return diffrhythm2_yield(dr2_srv, req.body); });
      } else if (req.method == "POST" && req.path == "/v1/diffrhythm2/load") {
        reply([&] { return diffrhythm2_load(dr2_srv); });
      } else if (req.method == "POST" && (req.path == "/generate" || req.path == "/v1/audio/generations" || req.path == "/v1/diffrhythm2/generate")) {
        reply([&] { return diffrhythm2_generate(dr2_srv, req.body); });
      } else {
        send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "unknown diffrhythm2 endpoint"}});
      }
      return;
    } else if (st.soulxsinger_srv) {
      SoulXSingerServer& sx = *st.soulxsinger_srv;
      if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/soulxsinger/health")) {
        try { send_json(client_fd, 200, "OK", soulxsinger_health(sx, st.device, st.gpu_name)); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else if (req.method == "POST" && (req.path == "/yield" || req.path == "/free" || req.path == "/v1/soulxsinger/unload")) {
        try { send_json(client_fd, 200, "OK", soulxsinger_yield(sx, st.device)); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else if (req.method == "POST" && req.path == "/v1/soulxsinger/load") {
        try { send_json(client_fd, 200, "OK", soulxsinger_load(sx, st.device)); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else if (req.method == "POST" && (req.path == "/convert" || req.path == "/v1/audio/svc" || req.path == "/v1/soulxsinger/convert")) {
        try { send_json(client_fd, 200, "OK", soulxsinger_convert(sx, req.body, st.device)); }
        catch (const std::exception& e) {
          const int status = soulxsinger_error_status(e);
          send_json(client_fd, status, status == 400 ? "Bad Request" : "Internal Server Error", {{"ok", false}, {"error", e.what()}});
        }
      } else {
        send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "unknown soulxsinger endpoint"}});
      }
      return;
    } else if (st.songgen_srv) {
      SonggenServer& sg_srv = *st.songgen_srv;
      const auto reply = [&](auto&& call) {
        try { send_json(client_fd, 200, "OK", call()); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      };
      if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/songgen/health")) {
        reply([&] { return songgen_health(sg_srv, st.gpu_name); });
      } else if (req.method == "POST" && (req.path == "/yield" || req.path == "/free" || req.path == "/v1/songgen/unload")) {
        reply([&] { return songgen_yield(sg_srv, req.body); });
      } else if (req.method == "POST" && req.path == "/v1/songgen/load") {
        reply([&] { return songgen_load(sg_srv); });
      } else if (req.method == "POST" && (req.path == "/generate" || req.path == "/v1/audio/generations" || req.path == "/v1/songgen/generate")) {
        reply([&] { return songgen_generate(sg_srv, req.body); });
      } else {
        send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "unknown songgen endpoint"}});
      }
      return;
    } else if (st.yue2_srv) {
      if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/yue2/health")) {
        send_json(client_fd, 200, "OK", yue2_health(*st.yue2_srv, st.device, st.gpu_name));
      } else if (req.method == "POST" && (req.path == "/free" || req.path == "/v1/yue2/unload")) {
        send_json(client_fd, 200, "OK", yue2_unload(*st.yue2_srv, st.device));
      } else if (req.method == "POST" && req.path == "/v1/yue2/load") {
        try { send_json(client_fd, 200, "OK", yue2_load(*st.yue2_srv, req.body, st.device)); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else if (req.method == "POST" && (req.path == "/v1/yue2/generate" || req.path == "/v1/yue2/song" || req.path == "/v1/yue2/instrumental")) {
        const std::string forced = (req.path == "/v1/yue2/song") ? "render_song" : ((req.path == "/v1/yue2/instrumental") ? "render_instrumental" : "");
        try { send_json(client_fd, 200, "OK", yue2_generate(*st.yue2_srv, req.body, forced, st.device)); }
        catch (const nlohmann::json::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::invalid_argument& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
        catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
      } else {
        send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "unknown yue2 endpoint"}});
      }
      return;
    }
    if (req.method == "GET" && req.path == "/health") {
      const auto [free_mb, total_mb] = vram_mb(st.device);
      send_json(client_fd, 200, "OK",
                {{"ok", true}, {"ready", true}, {"abi_version", h3_abi_version()}, {"gpu", st.gpu_name},
                 {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb},
                 {"preload_codecs", st.preload_codecs}, {"renders", st.renders.load(std::memory_order_relaxed)}});
    } else if (req.method == "POST" && req.path == "/free") {
      std::lock_guard<std::mutex> lock(st.render_mu);
      if (h3_free_vram(st.engine)) {
        send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", h3_error(st.engine)}});
      } else {
        const auto [free_mb, total_mb] = vram_mb(st.device);
        send_json(client_fd, 200, "OK", {{"ok", true}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb}});
      }
    } else if (req.method == "POST" && req.path == "/render") {
      RenderJob job;
      try { job = parse_render_json(req.body); }
      catch (const std::exception& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); return; }
      try { send_json(client_fd, 200, "OK", execute_render(st, job)); }
      catch (const BadRequestError& e) { send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}}); }
      catch (const std::exception& e) { send_json(client_fd, 500, "Internal Server Error", {{"ok", false}, {"error", e.what()}}); }
    } else {
      send_json(client_fd, 404, "Not Found", {{"ok", false}, {"error", "not found"}});
    }
  } catch (const std::exception& e) {
    send_json(client_fd, 400, "Bad Request", {{"ok", false}, {"error", e.what()}});
  }
}

struct WorkerPool {
  std::mutex mu;
  std::condition_variable cv;
  int active = 0;

  void wait_idle() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return active == 0; });
  }
};

void install_serve_signals() {
#ifdef _WIN32
  g_stop.store(false, std::memory_order_release);
  ::SetConsoleCtrlHandler(win_ctrl, TRUE);
#else
  std::signal(SIGPIPE, SIG_IGN);
  struct sigaction sa{};
  sa.sa_handler = handle_signal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
  g_stop = 0;
#endif
}

Socket open_listen_socket(const std::string& host, int port, std::string& bind_host) {
  const Socket listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd == k_invalid_sock) throw std::runtime_error("serve: socket() failed: " + sock_err());
  SocketGuard fd_guard{listen_fd};
  int reuse = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

  bind_host = (ascii_lower(host) == "localhost") ? std::string("127.0.0.1") : host;
  sockaddr_in addr{};
  addr.sin_family = AF_INET, addr.sin_port = htons(static_cast<std::uint16_t>(port));
  if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1)
    throw std::runtime_error("serve: invalid IPv4 listen address '" + host + "'");
  if (::bind(listen_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0)
    throw std::runtime_error("serve: bind(" + bind_host + ":" + std::to_string(port) + ") failed: " + sock_err());
  if (::listen(listen_fd, 64) != 0) throw std::runtime_error("serve: listen() failed: " + sock_err());
  fd_guard.fd = k_invalid_sock;
  return listen_fd;
}

PeerYield yield_one(int port, const std::string& path, int connect_ms, int reply_ms) {
  const auto t0 = Clock::now();
  PeerYield r;
  r.port = port;
  const auto done = [&](std::string error) {
    r.error = std::move(error);
    r.ms = since_ms(t0);
    return r;
  };
  const Socket fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd == k_invalid_sock) return done("socket() failed: " + sock_err());
  SocketGuard fd_guard{fd};
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<std::uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  set_nonblocking(fd, true);
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
    if (!connect_pending()) return done("connect failed: " + sock_err());
    fd_set wfds, efds;
    FD_ZERO(&wfds);
    FD_ZERO(&efds);
    FD_SET(fd, &wfds);
    FD_SET(fd, &efds);
    timeval tv{};
    tv.tv_sec = connect_ms / 1000;
    tv.tv_usec = (connect_ms % 1000) * 1000;
    if (::select(static_cast<int>(fd) + 1, nullptr, &wfds, &efds, &tv) <= 0) return done("connect timed out");
    int err = 0;
    socklen_t len = sizeof(err);
    ::getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&err), &len);
    if (err != 0 || FD_ISSET(fd, &efds)) return done("connection refused");
  }
  set_nonblocking(fd, false);
  set_sock_timeout(fd, SO_SNDTIMEO, k_io_deadline_s);
  set_sock_timeout(fd, SO_RCVTIMEO, 1);
  const std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                          "\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
  if (!send_all_bytes(fd, req.data(), req.size())) return done("send failed: " + sock_err());
  const auto deadline = t0 + std::chrono::milliseconds(reply_ms);
  std::string head;
  char chunk[512];
  while (head.find("\r\n") == std::string::npos && head.size() < 4096) {
    if (Clock::now() >= deadline) return done("no reply within " + std::to_string(reply_ms) + " ms");
    const std::ptrdiff_t n = sock_recv(fd, chunk, sizeof chunk);
    if (n < 0 && sock_retryable()) continue;
    if (n <= 0) break;
    head.append(chunk, static_cast<std::size_t>(n));
  }
  // "HTTP/1.1 200 OK"
  const std::size_t sp = head.find(' ');
  if (head.rfind("HTTP/", 0) != 0 || sp == std::string::npos || head.size() < sp + 4) return done("no HTTP status line");
  int status = 0;
  if (!read_integer(std::string_view(head).substr(sp + 1, 3), status)) return done("bad HTTP status line");
  r.reached = true;
  r.status = status;
  return done(status >= 200 && status < 300 ? std::string() : "HTTP " + std::to_string(status));
}

void handle_http_client(Socket client_fd, ServerState& st, WorkerPool& pool) {
  bool busy = false;
  {
    std::lock_guard<std::mutex> lk(pool.mu);
    if (pool.active >= k_max_workers) busy = true;
    else ++pool.active;
  }
  if (busy) {
    set_sock_timeout(client_fd, SO_SNDTIMEO, 2);
    send_json(client_fd, 503, "Service Unavailable", {{"ok", false}, {"error", "server busy"}});
    close_sock(client_fd);
    return;
  }
  try {
    std::thread([client_fd, &st, &pool] {
      try { handle_client(client_fd, st); } catch (...) {}
      std::lock_guard<std::mutex> lk(pool.mu);
      --pool.active;
      pool.cv.notify_all();
    }).detach();
  } catch (...) {
    close_sock(client_fd);
    std::lock_guard<std::mutex> lk(pool.mu);
    --pool.active;
    pool.cv.notify_all();
  }
}

}

std::vector<PeerYield> yield_peers(const std::vector<int>& ports, const std::string& path, int connect_ms, int reply_ms) {
  std::vector<PeerYield> results(ports.size());
  std::vector<std::thread> threads;
  threads.reserve(ports.size());
  for (std::size_t i = 0; i < ports.size(); ++i) {
    threads.emplace_back([&results, &ports, &path, connect_ms, reply_ms, i] {
      try {
        results[i] = yield_one(ports[i], path, connect_ms, reply_ms);
      } catch (const std::exception& e) {
        results[i].port = ports[i];
        results[i].error = e.what();
      }
    });
  }
  for (std::thread& t : threads) t.join();
  return results;
}

int run_serve(const ServeConfig& cfg) {
#ifdef _WIN32
  WsaGuard wsa_guard;
#endif
  install_serve_signals();

  const auto start = Clock::now();
  ServerState st;
  st.device = cfg.device;
  st.base_options.push_back("preload_codecs=on");
  for (const std::string& opt : cfg.engine_options) {
    if (opt == "preload_codecs=off" || opt == "preload_codecs=0" || opt == "preload_codecs=false") st.preload_codecs = false;
    else if (opt == "preload_codecs=on" || opt == "preload_codecs=1" || opt == "preload_codecs=true") st.preload_codecs = true;
  }
  st.base_options.insert(st.base_options.end(), cfg.engine_options.begin(), cfg.engine_options.end());
  st.last_options = st.base_options;

  struct EngineGuard { h3_engine*& p; ~EngineGuard() { if (p) h3_close(p); } } eng_guard{st.engine};
  if (cfg.longcat.enabled) {
    st.longcat_srv = create_longcat_server(cfg.longcat, cfg.device);
  } else if (cfg.qwen21.enabled) {
    st.qwen21_srv = create_qwen21_server(cfg.qwen21, cfg.device);
  } else if (cfg.qwen3tts.enabled) {
    st.qwen3tts_srv = create_qwen3tts_server(cfg.qwen3tts, cfg.device);
  } else if (cfg.acestep.enabled) {
    st.acestep_srv = create_acestep_server(cfg.acestep, cfg.device);
  } else if (cfg.music3.enabled) {
    st.music3_srv = create_music3_server(cfg.music3, cfg.device);
  } else if (cfg.acemusic.enabled) {
    st.acemusic_srv = create_acemusic_server(cfg.acemusic, cfg.device);
  } else if (cfg.diffrhythm2.enabled) {
    st.diffrhythm2_srv = create_diffrhythm2_server(cfg.diffrhythm2, cfg.device, cfg.port);
  } else if (cfg.soulxsinger.enabled) {
    SoulXSingerServeConfig sx_cfg = cfg.soulxsinger;
    sx_cfg.port = cfg.port;
    st.soulxsinger_srv = create_soulxsinger_server(sx_cfg, cfg.device);
  } else if (cfg.songgen.enabled) {
    st.songgen_srv = create_songgen_server(cfg.songgen, cfg.device, cfg.port);
  } else if (cfg.yue2.enabled) {
    st.yue2_srv = create_yue2_server(cfg.yue2, cfg.device);
  } else {
    std::vector<const char*> ptrs;
    ptrs.reserve(st.base_options.size());
    for (const std::string& o : st.base_options) ptrs.push_back(o.c_str());
    st.engine = h3_open(ptrs.data(), int(ptrs.size()));
    if (!st.engine) throw std::runtime_error(h3_error(nullptr));
  }

  cudaDeviceProp props{};
  st.gpu_name = (cudaGetDeviceProperties(&props, cfg.device) == cudaSuccess) ? parse::clean_gpu_name(props.name) : "CUDA GPU";

  std::string bind_host;
  const Socket listen_fd = open_listen_socket(cfg.host, cfg.port, bind_host);
  SocketGuard fd_guard{listen_fd};

  std::fprintf(stderr, "tela serve: listening on %s:%d gpu=%s ready_s=%.2f\n", bind_host.c_str(), cfg.port,
               st.gpu_name.c_str(), since_ms(start) / 1000.0);
  std::fflush(stderr);

  WorkerPool pool;
  while (!stop_requested()) {
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(listen_fd, &rfds);
    timeval tv{.tv_sec = 0, .tv_usec = 500000};
    if (::select(static_cast<int>(listen_fd) + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;

    sockaddr_in peer{};
    socklen_t peer_len = sizeof(peer);
    const Socket client_fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&peer), &peer_len);
    if (client_fd == k_invalid_sock) {
      if (!sock_eintr() && !stop_requested()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    handle_http_client(client_fd, st, pool);
  }

  pool.wait_idle();
  std::fprintf(stderr, "tela serve: shutdown complete (renders=%llu)\n",
               static_cast<unsigned long long>(st.renders.load(std::memory_order_relaxed)));
  std::fflush(stderr);
  return 0;
}

}
