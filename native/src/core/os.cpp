#include "core/os.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <io.h>
#  include <psapi.h>
#else
#  include <cerrno>
#  include <csignal>
#  include <fstream>
#  include <fcntl.h>
#  include <poll.h>
#  include <spawn.h>
#  include <sys/ioctl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <sys/wait.h>
#  include <unistd.h>
extern char** environ;
#endif

namespace h3::os {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kHugePage = std::size_t(2) << 20;

std::size_t host_mem_override_bytes() noexcept {
  const std::string env = env_var("H3_HOST_RAM_MB");
  if (env.empty()) return 0;
  char* end = nullptr;
  const long long mb = std::strtoll(env.c_str(), &end, 10);
  if (end == env.c_str() || mb <= 0) return 0;
  return static_cast<std::size_t>(mb) << 20;
}

#ifndef _WIN32
std::size_t os_page_size() noexcept {
  static const std::size_t page = [] {
    const long sz = ::sysconf(_SC_PAGESIZE);
    return sz > 0 ? static_cast<std::size_t>(sz) : std::size_t(4096);
  }();
  return page;
}

std::size_t round_up_page(std::size_t bytes) noexcept {
  const std::size_t pg = os_page_size();
  return (bytes + pg - 1) / pg * pg;
}

struct LinuxMemInfo {
  std::size_t total = 0;
  std::size_t available = 0;
};

LinuxMemInfo read_proc_meminfo() noexcept {
  LinuxMemInfo info;
  try {
    std::ifstream in("/proc/meminfo");
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("MemTotal:", 0) == 0) info.total = std::strtoull(line.c_str() + 9, nullptr, 10) * 1024ULL;
      else if (line.rfind("MemAvailable:", 0) == 0) info.available = std::strtoull(line.c_str() + 13, nullptr, 10) * 1024ULL;
      if (info.total > 0 && info.available > 0) break;
    }
  } catch (...) {
  }
  return info;
}

bool make_cloexec_pipe(int fds[2]) noexcept {
  if (::pipe(fds) != 0) return false;
  if (::fcntl(fds[0], F_SETFD, FD_CLOEXEC) != 0 || ::fcntl(fds[1], F_SETFD, FD_CLOEXEC) != 0) {
    ::close(fds[0]);
    ::close(fds[1]);
    fds[0] = fds[1] = -1;
    return false;
  }
  return true;
}

void ignore_sigpipe_once() noexcept {
  static std::once_flag once;
  std::call_once(once, [] { std::signal(SIGPIPE, SIG_IGN); });
}
#else
std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  if (n <= 0) throw std::runtime_error("os: MultiByteToWideChar failed");
  std::wstring out(static_cast<std::size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
  return out;
}

std::wstring quote_win_arg(const std::wstring& arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
  std::wstring out = L"\"";
  for (std::size_t i = 0; i < arg.size();) {
    std::size_t slashes = 0;
    while (i < arg.size() && arg[i] == L'\\') ++slashes, ++i;
    if (i == arg.size()) {
      out.append(slashes * 2, L'\\');
      break;
    }
    if (arg[i] == L'"') {
      out.append(slashes * 2 + 1, L'\\');
      out.push_back(L'"');
    } else {
      out.append(slashes, L'\\');
      out.push_back(arg[i]);
    }
    ++i;
  }
  out.push_back(L'"');
  return out;
}
#endif

}

MappedFile::MappedFile(const fs::path& path) {
#ifdef _WIN32
  HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
  if (file == INVALID_HANDLE_VALUE)
    throw std::runtime_error(path.string() + ": cannot open (win32 error " + std::to_string(GetLastError()) + ")");
  FILE_BASIC_INFO binfo{};
  if (!GetFileInformationByHandleEx(file, FileBasicInfo, &binfo, sizeof(binfo))) {
    const DWORD err = GetLastError();
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": cannot query attributes (win32 error " + std::to_string(err) + ")");
  }
  if (binfo.FileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) {
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": symlink/reparse point or directory rejected");
  }
  LARGE_INTEGER li{};
  if (!GetFileSizeEx(file, &li) || li.QuadPart < 0) {
    const DWORD err = GetLastError();
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": cannot stat (win32 error " + std::to_string(err) + ")");
  }
  size_ = static_cast<std::size_t>(li.QuadPart);
  if (size_ == 0) {
    CloseHandle(file);
    return;
  }
  HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!map) {
    const DWORD err = GetLastError();
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": CreateFileMappingW failed (win32 error " + std::to_string(err) + ")");
  }
  void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
  if (!view) {
    const DWORD err = GetLastError();
    CloseHandle(map);
    CloseHandle(file);
    throw std::runtime_error(path.string() + ": MapViewOfFile failed (win32 error " + std::to_string(err) + ")");
  }
  data_ = static_cast<const std::byte*>(view);
  file_handle_ = file;
  map_handle_ = map;
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) throw std::runtime_error(path.string() + ": cannot open: " + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error(path.string() + ": cannot stat: " + std::strerror(err));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    throw std::runtime_error(path.string() + ": not a regular file");
  }
  size_ = static_cast<std::size_t>(st.st_size);
  if (size_ == 0) {
    ::close(fd);
    return;
  }
  void* view = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  const int err = errno;
  ::close(fd);
  if (view == MAP_FAILED) {
    size_ = 0;
    throw std::runtime_error(path.string() + ": cannot map: " + std::strerror(err));
  }
  data_ = static_cast<const std::byte*>(view);
  fd_ = -1;
#endif
}

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
#ifdef _WIN32
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      map_handle_(std::exchange(other.map_handle_, nullptr))
#else
      fd_(std::exchange(other.fd_, -1))
#endif
{
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this == &other) return *this;
  close();
  data_ = std::exchange(other.data_, nullptr);
  size_ = std::exchange(other.size_, 0);
#ifdef _WIN32
  file_handle_ = std::exchange(other.file_handle_, nullptr);
  map_handle_ = std::exchange(other.map_handle_, nullptr);
#else
  fd_ = std::exchange(other.fd_, -1);
#endif
  return *this;
}

void MappedFile::close() noexcept {
#ifdef _WIN32
  if (data_) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (map_handle_) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_) {
    ::munmap(const_cast<std::byte*>(data_), size_);
    data_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
  size_ = 0;
}

void MappedFile::advise_sequential() const noexcept {
#ifndef _WIN32
  if (data_ && size_ > 0) ::madvise(const_cast<std::byte*>(data_), size_, MADV_SEQUENTIAL);
#endif
}

void MappedFile::advise_dontneed(std::size_t offset, std::size_t bytes) const noexcept {
#ifdef _WIN32
  if (data_ && size_ > 0 && offset == 0 && bytes == 0) {
    // Reclaim clean MapViewOfFile working-set pages back to Standby so GlobalMemoryStatusEx reflects free RAM.
    K32EmptyWorkingSet(GetCurrentProcess());
  }
#else
  if (!data_ || size_ == 0 || offset >= size_) return;
  const std::size_t pg = os_page_size();
  const std::size_t begin = (offset + pg - 1) / pg * pg;
  const std::size_t end = (bytes == 0 || bytes > size_ - offset) ? size_ : offset + bytes;
  if (begin < end) ::madvise(const_cast<std::byte*>(data_) + begin, end - begin, MADV_DONTNEED);
#endif
}

Process::Process(const std::vector<std::string>& args, bool pipe_stdin, bool pipe_stdout, bool merge_stderr) {
  if (args.empty()) throw std::invalid_argument("os::Process: empty argv");
  name_ = args[0];
#ifdef _WIN32
  std::wstring cmdline;
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (i > 0) cmdline.push_back(L' ');
    cmdline += quote_win_arg(utf8_to_wide(args[i]));
  }
  SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  HANDLE in_rd = nullptr, in_wr = nullptr, out_rd = nullptr, out_wr = nullptr;
  auto close_all = [&] {
    for (HANDLE h : {in_rd, in_wr, out_rd, out_wr})
      if (h) CloseHandle(h);
  };
  if (pipe_stdin) {
    if (!CreatePipe(&in_rd, &in_wr, &sa, 0)) throw std::runtime_error(name_ + ": CreatePipe(stdin) failed");
    SetHandleInformation(in_wr, HANDLE_FLAG_INHERIT, 0);
  }
  if (pipe_stdout) {
    if (!CreatePipe(&out_rd, &out_wr, &sa, 0)) {
      close_all();
      throw std::runtime_error(name_ + ": CreatePipe(stdout) failed");
    }
    SetHandleInformation(out_rd, HANDLE_FLAG_INHERIT, 0);
  }

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = pipe_stdin ? in_rd : GetStdHandle(STD_INPUT_HANDLE);
  si.hStdOutput = pipe_stdout ? out_wr : GetStdHandle(STD_OUTPUT_HANDLE);
  si.hStdError = (pipe_stdout && merge_stderr) ? out_wr : GetStdHandle(STD_ERROR_HANDLE);

  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
  if (in_rd) CloseHandle(in_rd), in_rd = nullptr;
  if (out_wr) CloseHandle(out_wr), out_wr = nullptr;
  if (!ok) {
    const DWORD err = GetLastError();
    close_all();
    throw std::runtime_error(name_ + ": CreateProcessW failed (win32 error " + std::to_string(err) + ")");
  }
  CloseHandle(pi.hThread);
  process_ = pi.hProcess;
  in_ = in_wr;
  out_ = out_rd;
#else
  int in[2] = {-1, -1}, out[2] = {-1, -1};
  auto close_pipes = [&] {
    for (int fd : {in[0], in[1], out[0], out[1]})
      if (fd >= 0) ::close(fd);
  };
  if ((pipe_stdin && !make_cloexec_pipe(in)) || (pipe_stdout && !make_cloexec_pipe(out))) {
    close_pipes();
    throw std::runtime_error(name_ + ": pipe failed");
  }
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  if (posix_spawn_file_actions_init(&actions) != 0) {
    close_pipes();
    throw std::runtime_error(name_ + ": posix_spawn_file_actions_init failed");
  }
  if (pipe_stdin) {
    posix_spawn_file_actions_adddup2(&actions, in[0], STDIN_FILENO);
    posix_spawn_file_actions_addclose(&actions, in[0]);
    posix_spawn_file_actions_addclose(&actions, in[1]);
  }
  if (pipe_stdout) {
    posix_spawn_file_actions_adddup2(&actions, out[1], STDOUT_FILENO);
    if (merge_stderr) posix_spawn_file_actions_adddup2(&actions, out[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, out[0]);
    posix_spawn_file_actions_addclose(&actions, out[1]);
  }
  pid_t child = -1;
  const int rc = ::posix_spawnp(&child, argv[0], &actions, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  if (rc != 0) {
    close_pipes();
    throw std::runtime_error(name_ + ": posix_spawnp failed: " + std::string(std::strerror(rc)));
  }
  pid_ = static_cast<std::int64_t>(child);
  if (pipe_stdin) {
    ::close(in[0]);
    in_ = in[1];
    ignore_sigpipe_once();
  }
  if (pipe_stdout) {
    ::close(out[1]);
    out_ = out[0];
  }
#endif
}

Process::~Process() {
#ifdef _WIN32
  if (in_) CloseHandle(static_cast<HANDLE>(in_));
  if (out_) CloseHandle(static_cast<HANDLE>(out_));
  if (process_) {
    WaitForSingleObject(static_cast<HANDLE>(process_), INFINITE);
    CloseHandle(static_cast<HANDLE>(process_));
  }
#else
  if (in_ >= 0) ::close(in_);
  if (out_ >= 0) ::close(out_);
  while (pid_ > 0 && ::waitpid(static_cast<pid_t>(pid_), nullptr, 0) < 0 && errno == EINTR) {}
#endif
}

void Process::write_all(const void* data, std::size_t bytes) const {
  if (bytes == 0) return;
  if (!data) throw std::invalid_argument(name_ + ": null write buffer");
  const auto* p = static_cast<const std::uint8_t*>(data);
#ifdef _WIN32
  if (!in_) throw std::logic_error(name_ + ": stdin pipe is not open");
  for (std::size_t sent = 0; sent < bytes;) {
    const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(bytes - sent, std::size_t(64) << 20));
    DWORD wrote = 0;
    if (!WriteFile(static_cast<HANDLE>(in_), p + sent, chunk, &wrote, nullptr) || wrote == 0)
      throw std::runtime_error(name_ + ": WriteFile failed (win32 error " + std::to_string(GetLastError()) + ")");
    sent += wrote;
  }
#else
  if (in_ < 0) throw std::logic_error(name_ + ": stdin pipe is not open");
  for (std::size_t sent = 0; sent < bytes;) {
    const ssize_t n = ::write(in_, p + sent, bytes - sent);
    if (n > 0) sent += static_cast<std::size_t>(n);
    else if (n < 0 && errno == EINTR) continue;
    else throw std::runtime_error(name_ + " stopped reading its input");
  }
#endif
}

std::vector<std::uint8_t> Process::read_all() const {
  std::vector<std::uint8_t> out;
  std::uint8_t chunk[1 << 16];
#ifdef _WIN32
  if (!out_) throw std::logic_error(name_ + ": stdout pipe is not open");
  for (;;) {
    DWORD got = 0;
    const BOOL ok = ReadFile(static_cast<HANDLE>(out_), chunk, sizeof(chunk), &got, nullptr);
    if (got > 0) out.insert(out.end(), chunk, chunk + got);
    if (!ok) {
      const DWORD err = GetLastError();
      if (err == ERROR_BROKEN_PIPE) break;
      throw std::runtime_error("reading " + name_ + " failed (win32 error " + std::to_string(err) + ")");
    }
    if (got == 0) break;
  }
#else
  if (out_ < 0) throw std::logic_error(name_ + ": stdout pipe is not open");
  for (;;) {
    const ssize_t n = ::read(out_, chunk, sizeof(chunk));
    if (n == 0) break;
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("reading " + name_ + " failed");
    }
    out.insert(out.end(), chunk, chunk + n);
  }
#endif
  return out;
}

std::vector<std::uint8_t> Process::read_all_bounded(std::size_t max_bytes, int timeout_ms) {
  std::vector<std::uint8_t> out;
  std::uint8_t chunk[1 << 16];
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  if (timeout_ms > 0) {
    has_deadline_ = true;
    deadline_ns_ =
        std::chrono::duration_cast<std::chrono::nanoseconds>((start + std::chrono::milliseconds(timeout_ms)).time_since_epoch())
            .count();
  }
  const auto abort_child = [&]() {
#ifdef _WIN32
    if (process_) {
      TerminateProcess(static_cast<HANDLE>(process_), 1);
      WaitForSingleObject(static_cast<HANDLE>(process_), 2000);
      CloseHandle(static_cast<HANDLE>(process_));
      process_ = nullptr;
    }
    if (in_) CloseHandle(static_cast<HANDLE>(in_)), in_ = nullptr;
    if (out_) CloseHandle(static_cast<HANDLE>(out_)), out_ = nullptr;
#else
    if (pid_ > 0) {
      ::kill(static_cast<pid_t>(pid_), SIGKILL);
      while (::waitpid(static_cast<pid_t>(pid_), nullptr, 0) < 0 && errno == EINTR) {}
      pid_ = 0;
    }
    if (in_ >= 0) ::close(in_), in_ = -1;
    if (out_ >= 0) ::close(out_), out_ = -1;
#endif
  };
  auto check_deadline = [&]() {
    if (timeout_ms > 0) {
      const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
      if (elapsed > timeout_ms) {
        abort_child();
        throw std::runtime_error(name_ + " timed out after " + std::to_string(timeout_ms) + " ms");
      }
    }
  };
#ifdef _WIN32
  if (!out_) throw std::logic_error(name_ + ": stdout pipe is not open");
  for (;;) {
    check_deadline();
    DWORD avail = 0;
    if (!PeekNamedPipe(static_cast<HANDLE>(out_), nullptr, 0, nullptr, &avail, nullptr)) {
      const DWORD err = GetLastError();
      if (err == ERROR_BROKEN_PIPE) break;
      abort_child();
      throw std::runtime_error("peeking " + name_ + " failed (win32 error " + std::to_string(err) + ")");
    }
    if (avail == 0) {
      if (process_ && WaitForSingleObject(static_cast<HANDLE>(process_), 20) == WAIT_OBJECT_0) {
        if (!PeekNamedPipe(static_cast<HANDLE>(out_), nullptr, 0, nullptr, &avail, nullptr) || avail == 0) break;
      }
      continue;
    }
    const DWORD want = static_cast<DWORD>(std::min<std::size_t>(avail, sizeof(chunk)));
    DWORD got = 0;
    const BOOL ok = ReadFile(static_cast<HANDLE>(out_), chunk, want, &got, nullptr);
    if (got > 0) {
      if (out.size() + got > max_bytes) {
        abort_child();
        throw std::runtime_error(name_ + " stdout exceeded live byte cap (" + std::to_string(max_bytes) + ")");
      }
      out.insert(out.end(), chunk, chunk + got);
    }
    if (!ok) {
      const DWORD err = GetLastError();
      if (err == ERROR_BROKEN_PIPE) break;
      abort_child();
      throw std::runtime_error("reading " + name_ + " failed (win32 error " + std::to_string(err) + ")");
    }
  }
#else
  if (out_ < 0) throw std::logic_error(name_ + ": stdout pipe is not open");
  for (;;) {
    check_deadline();
    int wait_ms = -1;
    if (timeout_ms > 0) {
      const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
      wait_ms = std::max<int>(1, timeout_ms - static_cast<int>(elapsed));
    }
    struct pollfd pfd {
      out_, POLLIN | POLLHUP | POLLERR, 0
    };
    const int pr = ::poll(&pfd, 1, wait_ms);
    if (pr == 0) {
      abort_child();
      throw std::runtime_error(name_ + " timed out after " + std::to_string(timeout_ms) + " ms");
    }
    if (pr < 0) {
      if (errno == EINTR) continue;
      abort_child();
      throw std::runtime_error("polling " + name_ + " failed");
    }
    const ssize_t n = ::read(out_, chunk, sizeof(chunk));
    if (n == 0) break;
    if (n < 0) {
      if (errno == EINTR) continue;
      abort_child();
      throw std::runtime_error("reading " + name_ + " failed");
    }
    if (out.size() + static_cast<std::size_t>(n) > max_bytes) {
      abort_child();
      throw std::runtime_error(name_ + " stdout exceeded live byte cap (" + std::to_string(max_bytes) + ")");
    }
    out.insert(out.end(), chunk, chunk + n);
  }
#endif
  return out;
}

int Process::finish(int timeout_ms) {
  using Clock = std::chrono::steady_clock;
  int eff_ms = timeout_ms;
  if (has_deadline_) {
    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    const std::int64_t rem_ms = (deadline_ns_ - now_ns) / 1000000LL;
    const int stored_ms = (rem_ms > 0) ? static_cast<int>(std::min<std::int64_t>(rem_ms, INT_MAX)) : 1;
    eff_ms = (eff_ms > 0) ? std::min(eff_ms, stored_ms) : stored_ms;
  }
#ifdef _WIN32
  if (in_) CloseHandle(static_cast<HANDLE>(in_)), in_ = nullptr;
  if (!process_) return -1;
  const DWORD wait_arg = (eff_ms > 0) ? static_cast<DWORD>(eff_ms) : INFINITE;
  const DWORD wr = WaitForSingleObject(static_cast<HANDLE>(process_), wait_arg);
  if (wr == WAIT_TIMEOUT) {
    TerminateProcess(static_cast<HANDLE>(process_), 1);
    WaitForSingleObject(static_cast<HANDLE>(process_), 2000);
    CloseHandle(static_cast<HANDLE>(process_));
    process_ = nullptr;
    if (out_) CloseHandle(static_cast<HANDLE>(out_)), out_ = nullptr;
    throw std::runtime_error(name_ + " timed out waiting for process exit");
  }
  DWORD code = 1;
  GetExitCodeProcess(static_cast<HANDLE>(process_), &code);
  CloseHandle(static_cast<HANDLE>(process_));
  process_ = nullptr;
  if (out_) CloseHandle(static_cast<HANDLE>(out_)), out_ = nullptr;
  return static_cast<int>(code);
#else
  if (in_ >= 0) ::close(in_), in_ = -1;
  if (pid_ <= 0) return -1;
  int status = 0;
  pid_t rc = -1;
  if (eff_ms > 0) {
    const auto end_tp = Clock::now() + std::chrono::milliseconds(eff_ms);
    for (;;) {
      rc = ::waitpid(static_cast<pid_t>(pid_), &status, WNOHANG);
      if (rc != 0) {
        if (rc < 0 && errno == EINTR) continue;
        break;
      }
      if (Clock::now() >= end_tp) {
        ::kill(static_cast<pid_t>(pid_), SIGKILL);
        while (::waitpid(static_cast<pid_t>(pid_), nullptr, 0) < 0 && errno == EINTR) {}
        pid_ = 0;
        if (out_ >= 0) ::close(out_), out_ = -1;
        throw std::runtime_error(name_ + " timed out waiting for process exit");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  } else {
    do {
      rc = ::waitpid(static_cast<pid_t>(pid_), &status, 0);
    } while (rc < 0 && errno == EINTR);
  }
  pid_ = 0;
  if (out_ >= 0) ::close(out_), out_ = -1;
  if (rc < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

void* alloc_hugepage(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("alloc_hugepage: size must be nonzero");
#ifdef _WIN32

  const std::size_t span = bytes + kHugePage;
  void* raw = VirtualAlloc(nullptr, span, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!raw) throw std::runtime_error("alloc_hugepage: VirtualAlloc of " + std::to_string(span) + " bytes failed");
  const auto base = reinterpret_cast<std::uintptr_t>(raw);
  const auto start = (base + kHugePage) & ~(std::uintptr_t(kHugePage) - 1);
  reinterpret_cast<void**>(start)[-1] = raw;
  return reinterpret_cast<void*>(start);
#else

  const std::size_t mapped = round_up_page(bytes);
  const std::size_t span = mapped + kHugePage;
  void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (raw == MAP_FAILED) throw std::runtime_error("alloc_hugepage: mmap of " + std::to_string(span) + " bytes failed");
  const auto base = reinterpret_cast<std::uintptr_t>(raw);
  const auto start = (base + kHugePage - 1) & ~(std::uintptr_t(kHugePage) - 1);
  if (start > base) ::munmap(raw, start - base);
  if (base + span > start + mapped) ::munmap(reinterpret_cast<void*>(start + mapped), base + span - start - mapped);
  void* ptr = reinterpret_cast<void*>(start);
  ::madvise(ptr, mapped, MADV_HUGEPAGE);
  return ptr;
#endif
}

void free_hugepage(void* ptr, std::size_t bytes) noexcept {
  if (!ptr) return;
#ifdef _WIN32
  (void)bytes;
  void* raw = reinterpret_cast<void**>(ptr)[-1];
  VirtualFree(raw, 0, MEM_RELEASE);
#else
  if (bytes == 0) return;
  ::munmap(ptr, round_up_page(bytes));
#endif
}

std::size_t host_mem_total_bytes() noexcept {
  if (const std::size_t over = host_mem_override_bytes(); over > 0) return over;
#ifdef _WIN32
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  return GlobalMemoryStatusEx(&st) ? static_cast<std::size_t>(st.ullTotalPhys) : 0;
#else
  return read_proc_meminfo().total;
#endif
}

std::size_t host_mem_available_bytes() noexcept {
  const std::size_t over = host_mem_override_bytes();
  std::size_t avail = 0;
#ifdef _WIN32
  MEMORYSTATUSEX st{};
  st.dwLength = sizeof(st);
  if (GlobalMemoryStatusEx(&st)) avail = static_cast<std::size_t>(st.ullAvailPhys);
#else
  avail = read_proc_meminfo().available;
#endif
  if (over > 0) return avail > 0 ? std::min(avail, over) : over;
  return avail;
}

bool is_tty(int fd) noexcept {
  if (fd < 0) return false;
#ifdef _WIN32
  return ::_isatty(fd) != 0;
#else
  return ::isatty(fd) != 0;
#endif
}

int terminal_cols(int fd) noexcept {
  if (fd < 0) return 0;
#ifdef _WIN32
  HANDLE h = INVALID_HANDLE_VALUE;
  if (fd == 1) h = GetStdHandle(STD_OUTPUT_HANDLE);
  else if (fd == 2) h = GetStdHandle(STD_ERROR_HANDLE);
  else {
    const std::intptr_t osf = ::_get_osfhandle(fd);
    if (osf != -1) h = reinterpret_cast<HANDLE>(osf);
  }
  if (h == INVALID_HANDLE_VALUE || h == nullptr) return 0;
  CONSOLE_SCREEN_BUFFER_INFO info{};
  if (!GetConsoleScreenBufferInfo(h, &info)) return 0;
  const int cols = int(info.srWindow.Right) - int(info.srWindow.Left) + 1;
  return cols > 0 ? cols : 0;
#else
  struct winsize ws {};
  if (::ioctl(fd, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) return int(ws.ws_col);
  return 0;
#endif
}

fs::path executable_dir() {
#ifdef _WIN32
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return {};
    if (n < buf.size()) {
      buf.resize(n);
      return fs::path(buf).parent_path();
    }
    buf.resize(buf.size() * 2);
  }
#else
  std::error_code ec;
  const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
  return (!ec && !exe.empty()) ? exe.parent_path() : fs::path{};
#endif
}

fs::path home_dir() {
#ifdef _WIN32
  if (const std::string p = env_var("USERPROFILE"); !p.empty()) return fs::path(p);
  const std::string drive = env_var("HOMEDRIVE"), path = env_var("HOMEPATH");
  if (!drive.empty() && !path.empty()) return fs::path(drive + path);
  return {};
#else
  const std::string p = env_var("HOME");
  return p.empty() ? fs::path{} : fs::path(p);
#endif
}

std::string env_var(const char* name) {
  if (!name || !*name) return {};
#ifdef _WIN32
  char* buf = nullptr;
  std::size_t len = 0;
  if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
  std::string out(buf);
  std::free(buf);
  return out;
#else
  const char* val = std::getenv(name);
  return val ? std::string(val) : std::string{};
#endif
}

void set_env(const char* name, const char* value) {
  if (!name || !*name) return;
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) ::setenv(name, value, 1);
  else ::unsetenv(name);
#endif
}

void unset_env(const char* name) {
  if (!name || !*name) return;
#ifdef _WIN32
  _putenv_s(name, "");
#else
  ::unsetenv(name);
#endif
}

std::uint64_t process_id() noexcept {
#ifdef _WIN32
  return static_cast<std::uint64_t>(GetCurrentProcessId());
#else
  return static_cast<std::uint64_t>(::getpid());
#endif
}

bool is_executable(const fs::path& path) noexcept {
  std::error_code ec;
  if (path.empty() || !fs::is_regular_file(path, ec)) return false;
#ifdef _WIN32
  return true;
#else
  return ::access(path.c_str(), X_OK) == 0;
#endif
}

std::FILE* popen_cmd(const char* cmd, const char* mode) noexcept {
  if (!cmd || !mode) return nullptr;
#ifdef _WIN32
  return ::_popen(cmd, mode);
#else
  return ::popen(cmd, mode);
#endif
}

int pclose_cmd(std::FILE* pipe) noexcept {
  if (!pipe) return -1;
#ifdef _WIN32
  return ::_pclose(pipe);
#else
  const int status = ::pclose(pipe);
  if (status < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

int run_subprocess_stdin(const std::vector<std::string>& args, const void* stdin_data, std::size_t stdin_bytes) {
  if (stdin_bytes > 0 && !stdin_data) throw std::invalid_argument("run_subprocess_stdin: null stdin_data");
  Process proc(args, true, false);
  if (stdin_bytes > 0) proc.write_all(stdin_data, stdin_bytes);
  return proc.finish();
}

namespace {

bool path_components_contain(const fs::path& root, const fs::path& target) {
  auto next_norm = [](auto it, auto end) {
    while (it != end && (it->empty() || *it == ".")) ++it;
    return it;
  };
  auto cmp_part = [](const fs::path& a, const fs::path& b) {
#ifdef _WIN32
    std::string sa = a.string(), sb = b.string();
    for (char& ch : sa) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    for (char& ch : sb) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return sa == sb;
#else
    return a.string() == b.string();
#endif
  };
  auto ri = next_norm(root.begin(), root.end());
  auto ti = next_norm(target.begin(), target.end());
  while (ri != root.end()) {
    if (ti == target.end() || !cmp_part(*ri, *ti)) return false;
    ++ri;
    ri = next_norm(ri, root.end());
    ++ti;
    ti = next_norm(ti, target.end());
  }
  return true;
}

fs::path strip_win_verbatim(const fs::path& p) {
#ifdef _WIN32
  std::wstring ws = p.wstring();
  if (ws.rfind(L"\\\\?\\UNC\\", 0) == 0) {
    throw std::invalid_argument("UNC final path rejected");
  }
  if (ws.rfind(L"\\\\?\\", 0) == 0) {
    return fs::path(ws.substr(4)).lexically_normal();
  }
#endif
  return p.lexically_normal();
}

#ifdef _WIN32
fs::path final_path_from_handle(HANDLE h) {
  DWORD need = GetFinalPathNameByHandleW(h, nullptr, 0, FILE_NAME_NORMALIZED);
  if (need == 0) throw std::runtime_error("GetFinalPathNameByHandleW failed");
  std::wstring buf(need + 1, L'\0');
  DWORD got = GetFinalPathNameByHandleW(h, buf.data(), static_cast<DWORD>(buf.size()), FILE_NAME_NORMALIZED);
  if (got == 0 || got >= buf.size()) throw std::runtime_error("GetFinalPathNameByHandleW read failed");
  buf.resize(got);
  return strip_win_verbatim(fs::path(buf));
}
#else
fs::path final_path_from_fd(int fd) {
#  ifdef __APPLE__
  char buf[PATH_MAX];
  if (::fcntl(fd, F_GETPATH, buf) != 0) throw std::runtime_error("F_GETPATH failed");
  return fs::path(buf).lexically_normal();
#  else
  std::error_code ec;
  fs::path link = fs::read_symlink("/proc/self/fd/" + std::to_string(fd), ec);
  if (ec) throw std::runtime_error("cannot resolve fd path");
  return link.lexically_normal();
#  endif
}
#endif

fs::path match_root_for(const fs::path& norm_target, const std::vector<fs::path>& roots) {
  if (roots.empty()) throw std::invalid_argument("security policy requires non-empty path roots");
  for (const auto& r : roots) {
    std::error_code ec;
    fs::path cr = fs::canonical(r, ec);
    if (ec) continue;
    cr = strip_win_verbatim(cr);
    if (path_components_contain(cr, norm_target)) return cr;
  }
  throw std::invalid_argument("path outside authorized roots: " + norm_target.string());
}

void verify_handle_within_roots(const fs::path& real_p, const std::vector<fs::path>& roots) {
  if (roots.empty()) return;
  bool ok = false;
  for (const auto& r : roots) {
    std::error_code ec;
    fs::path cr = fs::canonical(r, ec);
    if (ec) continue;
    cr = strip_win_verbatim(cr);
    if (path_components_contain(cr, real_p)) {
      ok = true;
      break;
    }
  }
  if (!ok) throw std::invalid_argument("handle resolved outside authorized roots: " + real_p.string());
}

}  // namespace

fs::path ensure_dir_in_roots(const fs::path& dir, const std::vector<fs::path>& roots) {
  const fs::path target_norm = strip_win_verbatim(dir.lexically_normal());
  const fs::path matched_root = match_root_for(target_norm, roots);
  const fs::path rel = target_norm.lexically_relative(matched_root);
#ifdef _WIN32
  auto open_dir_checked = [&](const fs::path& p) {
    HANDLE h = CreateFileW(p.c_str(), FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
      throw std::runtime_error("cannot verify dir handle: " + p.string());
    }
    FILE_BASIC_INFO binfo{};
    const BOOL ok_attr = GetFileInformationByHandleEx(h, FileBasicInfo, &binfo, sizeof(binfo));
    fs::path real_p;
    try {
      real_p = final_path_from_handle(h);
    } catch (...) {
      CloseHandle(h);
      throw;
    }
    CloseHandle(h);
    if (!ok_attr || (binfo.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
        !(binfo.FileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
      throw std::runtime_error("directory reparse/non-dir rejected: " + p.string());
    }
    verify_handle_within_roots(real_p, roots);
    return real_p;
  };
  fs::path cur = open_dir_checked(matched_root);
  for (const auto& comp : rel) {
    if (comp.empty() || comp == ".") continue;
    if (comp == "..") throw std::invalid_argument("dir traversal rejected");
    cur /= comp;
    if (!CreateDirectoryW(cur.c_str(), nullptr)) {
      const DWORD err = GetLastError();
      if (err != ERROR_ALREADY_EXISTS) {
        throw std::runtime_error("CreateDirectoryW failed (" + std::to_string(err) + "): " + cur.string());
      }
    }
    cur = open_dir_checked(cur);
  }
  return cur;
#else
  int dfd = ::open(matched_root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (dfd < 0) throw std::runtime_error("cannot open root dir: " + matched_root.string());
  try {
    verify_handle_within_roots(final_path_from_fd(dfd), roots);
    for (const auto& comp : rel) {
      if (comp.empty() || comp == ".") continue;
      if (comp == "..") throw std::invalid_argument("dir traversal rejected");
      const std::string cname = comp.string();
      if (::mkdirat(dfd, cname.c_str(), 0755) != 0 && errno != EEXIST) {
        throw std::runtime_error("mkdirat failed for " + cname + ": " + std::strerror(errno));
      }
      int next = ::openat(dfd, cname.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (next < 0) throw std::runtime_error("openat dir failed (reparse/symlink?): " + cname);
      ::close(dfd);
      dfd = next;
      verify_handle_within_roots(final_path_from_fd(dfd), roots);
    }
    fs::path res = final_path_from_fd(dfd);
    ::close(dfd);
    return res;
  } catch (...) {
    if (dfd >= 0) ::close(dfd);
    throw;
  }
#endif
}

void verify_regular_file_in_roots(const fs::path& path, const std::vector<fs::path>& roots) {
  (void)read_regular_file_bounded(path, 0, roots);
}

std::vector<std::byte> read_regular_file_bounded(const fs::path& path, std::size_t max_bytes,
                                                 const std::vector<fs::path>& roots) {
#ifdef _WIN32
  HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("cannot open file handle: " + path.string());
  }
  try {
    FILE_BASIC_INFO binfo{};
    if (!GetFileInformationByHandleEx(h, FileBasicInfo, &binfo, sizeof(binfo)) ||
        (binfo.FileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY))) {
      throw std::runtime_error("reparse point or directory rejected: " + path.string());
    }
    verify_handle_within_roots(final_path_from_handle(h), roots);
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(h, &li) || li.QuadPart <= 0) {
      throw std::runtime_error("empty or invalid regular file: " + path.string());
    }
    std::vector<std::byte> out;
    if (max_bytes > 0) {
      const std::size_t sz = static_cast<std::size_t>(li.QuadPart);
      if (sz > max_bytes) throw std::runtime_error("file exceeds size bound: " + path.string());
      out.resize(sz);
      std::size_t done = 0;
      while (done < sz) {
        const DWORD want = static_cast<DWORD>(std::min<std::size_t>(sz - done, 16u << 20));
        DWORD got = 0;
        if (!ReadFile(h, out.data() + done, want, &got, nullptr) || got == 0) {
          throw std::runtime_error("ReadFile failed: " + path.string());
        }
        done += got;
      }
    }
    CloseHandle(h);
    return out;
  } catch (...) {
    CloseHandle(h);
    throw;
  }
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("cannot open file (symlink?): " + path.string());
  try {
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
      throw std::runtime_error("not a non-empty regular file: " + path.string());
    }
    verify_handle_within_roots(final_path_from_fd(fd), roots);
    std::vector<std::byte> out;
    if (max_bytes > 0) {
      const std::size_t sz = static_cast<std::size_t>(st.st_size);
      if (sz > max_bytes) throw std::runtime_error("file exceeds size bound: " + path.string());
      out.resize(sz);
      std::size_t done = 0;
      while (done < sz) {
        const ssize_t n = ::read(fd, out.data() + done, sz - done);
        if (n > 0) done += static_cast<std::size_t>(n);
        else if (n < 0 && errno == EINTR) continue;
        else throw std::runtime_error("read failed: " + path.string());
      }
    }
    ::close(fd);
    return out;
  } catch (...) {
    ::close(fd);
    throw;
  }
#endif
}

void write_exclusive_file_in_roots(const fs::path& path, const std::vector<fs::path>& roots, const void* data,
                                   std::size_t bytes) {
  const fs::path safe_parent = ensure_dir_in_roots(path.parent_path(), roots);
  const fs::path full = safe_parent / path.filename();
#ifdef _WIN32
  HANDLE h = CreateFileW(full.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("cannot create exclusive file: " + full.string());
  }
  try {
    verify_handle_within_roots(final_path_from_handle(h), roots);
    const auto* p = static_cast<const std::byte*>(data);
    std::size_t done = 0;
    while (done < bytes) {
      const DWORD want = static_cast<DWORD>(std::min<std::size_t>(bytes - done, 16u << 20));
      DWORD wrote = 0;
      if (!WriteFile(h, p + done, want, &wrote, nullptr) || wrote == 0) {
        throw std::runtime_error("WriteFile failed: " + full.string());
      }
      done += wrote;
    }
    CloseHandle(h);
  } catch (...) {
    CloseHandle(h);
    DeleteFileW(full.c_str());
    throw;
  }
#else
  const int fd = ::open(full.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) throw std::runtime_error("cannot create exclusive file: " + full.string());
  try {
    verify_handle_within_roots(final_path_from_fd(fd), roots);
    const auto* p = static_cast<const std::byte*>(data);
    std::size_t done = 0;
    while (done < bytes) {
      const ssize_t n = ::write(fd, p + done, bytes - done);
      if (n > 0) done += static_cast<std::size_t>(n);
      else if (n < 0 && errno == EINTR) continue;
      else throw std::runtime_error("write failed: " + full.string());
    }
    ::close(fd);
  } catch (...) {
    ::close(fd);
    ::unlink(full.c_str());
    throw;
  }
#endif
}

namespace {

std::mutex g_publish_mu;

void publish_file_handle_bound_unlocked(const fs::path& src_tmp, const fs::path& dst_final,
                                        const std::vector<fs::path>& roots) {
  const fs::path safe_parent = ensure_dir_in_roots(dst_final.parent_path(), roots);
  const fs::path dst = safe_parent / dst_final.filename();
#ifdef _WIN32
  HANDLE h_dst_dir = CreateFileW(safe_parent.c_str(), FILE_LIST_DIRECTORY | FILE_ADD_FILE | SYNCHRONIZE,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                 FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
  if (h_dst_dir == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("cannot open verified destination directory: " + safe_parent.string());
  }
  HANDLE h_src = INVALID_HANDLE_VALUE;
  try {
    BY_HANDLE_FILE_INFORMATION dfi{};
    if (!GetFileInformationByHandle(h_dst_dir, &dfi) || (dfi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
        !(dfi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
      throw std::runtime_error("destination parent is not a real directory: " + safe_parent.string());
    }
    verify_handle_within_roots(final_path_from_handle(h_dst_dir), roots);

    h_src = CreateFileW(src_tmp.c_str(), DELETE | SYNCHRONIZE | FILE_READ_ATTRIBUTES,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h_src == INVALID_HANDLE_VALUE) {
      throw std::runtime_error("cannot open source file for handle-bound publish: " + src_tmp.string());
    }
    BY_HANDLE_FILE_INFORMATION fi{};
    if (!GetFileInformationByHandle(h_src, &fi) || (fi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
        (fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
      throw std::runtime_error("source is not a regular non-reparse file: " + src_tmp.string());
    }
    verify_handle_within_roots(final_path_from_handle(h_src), roots);
    const DWORD dst_attr = GetFileAttributesW(dst.c_str());
    if (dst_attr != INVALID_FILE_ATTRIBUTES &&
        ((dst_attr & FILE_ATTRIBUTE_REPARSE_POINT) || (dst_attr & FILE_ATTRIBUTE_DIRECTORY))) {
      throw std::runtime_error("refusing to publish onto symlink/directory destination: " + dst.string());
    }
    // Win32 SetFileInformationByHandle(FileRenameInfo) rejects non-NULL RootDirectory with ERROR_INVALID_PARAMETER (87).
    // Both h_dst_dir and h_src are already opened with FILE_FLAG_OPEN_REPARSE_POINT and verified inside roots above;
    // build the full path from the verified destination directory handle and pass RootDirectory = nullptr.
    const std::wstring dst_full = (final_path_from_handle(h_dst_dir) / dst_final.filename()).wstring();
    const std::size_t buf_sz = sizeof(FILE_RENAME_INFO) + (dst_full.size() + 1u) * sizeof(wchar_t);
    std::vector<std::byte> buf(buf_sz, std::byte{0});
    auto* ri = reinterpret_cast<FILE_RENAME_INFO*>(buf.data());
    ri->ReplaceIfExists = TRUE;
    ri->RootDirectory = nullptr;
    ri->FileNameLength = static_cast<DWORD>(dst_full.size() * sizeof(wchar_t));
    std::memcpy(ri->FileName, dst_full.c_str(), (dst_full.size() + 1u) * sizeof(wchar_t));
    if (!SetFileInformationByHandle(h_src, FileRenameInfo, ri, static_cast<DWORD>(buf_sz))) {
      const DWORD err = GetLastError();
      throw std::runtime_error("SetFileInformationByHandle(FileRenameInfo) failed (win32=" + std::to_string(err) +
                               ") publishing: " + dst.string());
    }
    CloseHandle(h_src);
    CloseHandle(h_dst_dir);
  } catch (...) {
    if (h_src != INVALID_HANDLE_VALUE) CloseHandle(h_src);
    CloseHandle(h_dst_dir);
    throw;
  }
#else
  const int src_dir_fd = ::open(src_tmp.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (src_dir_fd < 0) throw std::runtime_error("cannot open source parent dir: " + src_tmp.string());
  const int dst_dir_fd = ::open(safe_parent.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (dst_dir_fd < 0) {
    ::close(src_dir_fd);
    throw std::runtime_error("cannot open destination parent dir: " + safe_parent.string());
  }
  try {
    verify_handle_within_roots(final_path_from_fd(src_dir_fd), roots);
    verify_handle_within_roots(final_path_from_fd(dst_dir_fd), roots);
    struct stat st{};
    const std::string src_name = src_tmp.filename().string();
    const std::string dst_name = dst.filename().string();
    if (::fstatat(src_dir_fd, src_name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode)) {
      throw std::runtime_error("source is not a regular file: " + src_tmp.string());
    }
    struct stat dst_st{};
    if (::fstatat(dst_dir_fd, dst_name.c_str(), &dst_st, AT_SYMLINK_NOFOLLOW) == 0 && !S_ISREG(dst_st.st_mode)) {
      throw std::runtime_error("refusing to publish onto symlink/non-regular destination: " + dst.string());
    }
    if (::renameat(src_dir_fd, src_name.c_str(), dst_dir_fd, dst_name.c_str()) != 0) {
      throw std::runtime_error("renameat failed publishing: " + dst.string());
    }
    ::close(dst_dir_fd);
    ::close(src_dir_fd);
  } catch (...) {
    ::close(dst_dir_fd);
    ::close(src_dir_fd);
    throw;
  }
#endif
}

}  // namespace

void publish_file_in_roots(const fs::path& src_tmp, const fs::path& dst_final, const std::vector<fs::path>& roots) {
  std::lock_guard<std::mutex> lk(g_publish_mu);
  publish_file_handle_bound_unlocked(src_tmp, dst_final, roots);
}

void copy_regular_file_streaming_in_roots(const fs::path& src, const fs::path& dst,
                                          const std::vector<fs::path>& roots) {
  const fs::path safe_dst_parent = ensure_dir_in_roots(dst.parent_path(), roots);
  const fs::path full_dst = safe_dst_parent / dst.filename();
  std::vector<std::byte> buf(1u << 20);  // 1 MiB bounded streaming copy (supports 0-byte and >1 GiB files, #13).
#ifdef _WIN32
  HANDLE h_in = CreateFileW(src.c_str(), GENERIC_READ, FILE_SHARE_READ,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
  if (h_in == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("cannot open source for streaming backup: " + src.string());
  }
  HANDLE h_out = INVALID_HANDLE_VALUE;
  try {
    BY_HANDLE_FILE_INFORMATION fi{};
    if (!GetFileInformationByHandle(h_in, &fi) || (fi.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
        (fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
      throw std::runtime_error("backup source is not a regular non-reparse file: " + src.string());
    }
    LARGE_INTEGER expected_sz{};
    if (!GetFileSizeEx(h_in, &expected_sz) || expected_sz.QuadPart < 0) {
      throw std::runtime_error("GetFileSizeEx failed during streaming backup: " + src.string());
    }
    verify_handle_within_roots(final_path_from_handle(h_in), roots);
    h_out = CreateFileW(full_dst.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h_out == INVALID_HANDLE_VALUE) {
      throw std::runtime_error("cannot create exclusive backup file: " + full_dst.string());
    }
    verify_handle_within_roots(final_path_from_handle(h_out), roots);
    std::uint64_t total_copied = 0;
    for (;;) {
      DWORD got = 0;
      if (!ReadFile(h_in, buf.data(), static_cast<DWORD>(buf.size()), &got, nullptr)) {
        throw std::runtime_error("ReadFile failed during streaming backup: " + src.string());
      }
      if (got == 0) break;
      DWORD off = 0;
      while (off < got) {
        DWORD wrote = 0;
        if (!WriteFile(h_out, buf.data() + off, got - off, &wrote, nullptr) || wrote == 0) {
          throw std::runtime_error("WriteFile failed during streaming backup: " + full_dst.string());
        }
        off += wrote;
      }
      total_copied += got;
    }
    if (total_copied != static_cast<std::uint64_t>(expected_sz.QuadPart)) {
      throw std::runtime_error("streaming backup truncated/size mismatch: " + src.string());
    }
    CloseHandle(h_out);
    CloseHandle(h_in);
  } catch (...) {
    if (h_out != INVALID_HANDLE_VALUE) {
      CloseHandle(h_out);
      DeleteFileW(full_dst.c_str());
    }
    CloseHandle(h_in);
    throw;
  }
#else
  const int in_fd = ::open(src.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (in_fd < 0) throw std::runtime_error("cannot open source for streaming backup: " + src.string());
  int out_fd = -1;
  try {
    struct stat st{};
    if (::fstat(in_fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
      throw std::runtime_error("backup source is not a regular file: " + src.string());
    }
    const std::uint64_t expected_sz = static_cast<std::uint64_t>(st.st_size);
    verify_handle_within_roots(final_path_from_fd(in_fd), roots);
    out_fd = ::open(full_dst.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (out_fd < 0) throw std::runtime_error("cannot create exclusive backup file: " + full_dst.string());
    verify_handle_within_roots(final_path_from_fd(out_fd), roots);
    std::uint64_t total_copied = 0;
    for (;;) {
      const ssize_t n = ::read(in_fd, buf.data(), buf.size());
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("read failed during streaming backup: " + src.string());
      }
      std::size_t off = 0;
      while (off < static_cast<std::size_t>(n)) {
        const ssize_t w = ::write(out_fd, buf.data() + off, static_cast<std::size_t>(n) - off);
        if (w > 0) off += static_cast<std::size_t>(w);
        else if (w < 0 && errno == EINTR) continue;
        else throw std::runtime_error("write failed during streaming backup: " + full_dst.string());
      }
      total_copied += static_cast<std::uint64_t>(n);
    }
    struct stat st_after{};
    const auto mtime_changed = [](const struct stat& a, const struct stat& b) -> bool {
#ifdef __APPLE__
      return a.st_mtimespec.tv_sec != b.st_mtimespec.tv_sec || a.st_mtimespec.tv_nsec != b.st_mtimespec.tv_nsec;
#else
      return a.st_mtim.tv_sec != b.st_mtim.tv_sec || a.st_mtim.tv_nsec != b.st_mtim.tv_nsec;
#endif
    };
    if (total_copied != expected_sz || ::fstat(in_fd, &st_after) != 0 ||
        static_cast<std::uint64_t>(st_after.st_size) != expected_sz || mtime_changed(st, st_after)) {
      throw std::runtime_error("streaming backup truncated or source modified concurrently: " + src.string());
    }
    ::close(out_fd);
    ::close(in_fd);
  } catch (...) {
    if (out_fd >= 0) {
      ::close(out_fd);
      ::unlink(full_dst.c_str());
    }
    ::close(in_fd);
    throw;
  }
#endif
}

void publish_file_pair_in_roots(const fs::path& src1, const fs::path& dst1, const fs::path& src2,
                                const fs::path& dst2, const std::vector<fs::path>& roots) {
  std::lock_guard<std::mutex> lk(g_publish_mu);
  const fs::path p1 = ensure_dir_in_roots(dst1.parent_path(), roots);
  const fs::path final1 = p1 / dst1.filename();
  std::error_code ec;
  fs::path bak1;
  bool backed_up = false;
  // Streaming copy-backup preserves final1 continuously and handles 0-byte and >1 GiB regular files (#13).
  if (fs::exists(final1, ec) && !ec) {
    if (fs::is_symlink(final1, ec) || !fs::is_regular_file(final1, ec)) {
      throw std::runtime_error("refusing to replace non-regular primary destination: " + final1.string());
    }
    std::random_device rd;
    bak1 = p1 / (".bak_" + std::to_string(process_id()) + "_" + std::to_string(rd()) + "_" + dst1.filename().string());
    copy_regular_file_streaming_in_roots(final1, bak1, roots);
    backed_up = true;
  }
  try {
    publish_file_handle_bound_unlocked(src1, dst1, roots);
  } catch (...) {
    if (backed_up) fs::remove(bak1, ec);
    throw;
  }
  try {
    publish_file_handle_bound_unlocked(src2, dst2, roots);
  } catch (const std::exception& pub2_err) {
    try {
      if (backed_up) {
        publish_file_handle_bound_unlocked(bak1, dst1, roots);
      } else {
        std::error_code rm_ec;
        fs::remove(final1, rm_ec);
        if (rm_ec) throw std::runtime_error(rm_ec.message());
      }
    } catch (const std::exception& rb_err) {
      throw std::runtime_error(std::string("secondary publish failed (") + pub2_err.what() +
                               ") and rollback of primary failed (" + rb_err.what() +
                               (backed_up ? ("; backup preserved at " + bak1.string()) : "") + ")");
    }
    throw;
  }
  if (backed_up) fs::remove(bak1, ec);
}

}
