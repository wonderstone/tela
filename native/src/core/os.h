#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace h3::os {

class MappedFile {
 public:
  MappedFile() = default;
  explicit MappedFile(const std::filesystem::path& path);
  ~MappedFile();
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const std::byte* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  void advise_sequential() const noexcept;
  void advise_dontneed(std::size_t offset = 0, std::size_t bytes = 0) const noexcept;

 private:
  void close() noexcept;
  const std::byte* data_ = nullptr;
  std::size_t size_ = 0;
#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

class Process {
 public:
  Process(const std::vector<std::string>& args, bool pipe_stdin, bool pipe_stdout, bool merge_stderr = false);
  ~Process();
  Process(const Process&) = delete;
  Process& operator=(const Process&) = delete;

  void write_all(const void* data, std::size_t bytes) const;
  std::vector<std::uint8_t> read_all() const;
  std::vector<std::uint8_t> read_all_bounded(std::size_t max_bytes, int timeout_ms = 0);
  int finish(int timeout_ms = 0);

 private:
  std::string name_;
  bool has_deadline_ = false;
  std::int64_t deadline_ns_ = 0;
#ifdef _WIN32
  void* process_ = nullptr;
  void* in_ = nullptr;
  void* out_ = nullptr;
#else
  std::int64_t pid_ = 0;
  int in_ = -1;
  int out_ = -1;
#endif
};

void* alloc_hugepage(std::size_t bytes);
void free_hugepage(void* ptr, std::size_t bytes) noexcept;

std::size_t host_mem_available_bytes() noexcept;
std::size_t host_mem_total_bytes() noexcept;
bool is_tty(int fd) noexcept;
int terminal_cols(int fd) noexcept;
std::filesystem::path executable_dir();
std::filesystem::path home_dir();
std::string env_var(const char* name);
void set_env(const char* name, const char* value);
void unset_env(const char* name);
std::uint64_t process_id() noexcept;
bool is_executable(const std::filesystem::path& path) noexcept;

std::FILE* popen_cmd(const char* cmd, const char* mode) noexcept;
int pclose_cmd(std::FILE* pipe) noexcept;

int run_subprocess_stdin(const std::vector<std::string>& args, const void* stdin_data, std::size_t stdin_bytes);

// Handle-bound filesystem safety helpers (no symlink/reparse point traversal, final path bound inside roots).
std::filesystem::path ensure_dir_in_roots(const std::filesystem::path& dir,
                                          const std::vector<std::filesystem::path>& roots);
void verify_regular_file_in_roots(const std::filesystem::path& path,
                                  const std::vector<std::filesystem::path>& roots);
std::vector<std::byte> read_regular_file_bounded(const std::filesystem::path& path, std::size_t max_bytes,
                                                 const std::vector<std::filesystem::path>& roots = {});
void write_exclusive_file_in_roots(const std::filesystem::path& path,
                                   const std::vector<std::filesystem::path>& roots, const void* data,
                                   std::size_t bytes);
void publish_file_in_roots(const std::filesystem::path& src_tmp, const std::filesystem::path& dst_final,
                           const std::vector<std::filesystem::path>& roots);
void publish_file_pair_in_roots(const std::filesystem::path& src1, const std::filesystem::path& dst1,
                                const std::filesystem::path& src2, const std::filesystem::path& dst2,
                                const std::vector<std::filesystem::path>& roots);

}

namespace h3::env {

inline std::string str(const char* name) { return os::env_var(name); }

inline std::optional<int> integer(const char* name) {
  const std::string v = os::env_var(name);
  return v.empty() ? std::nullopt : std::optional<int>(std::atoi(v.c_str()));
}

inline std::optional<float> floating(const char* name) {
  const std::string v = os::env_var(name);
  return v.empty() ? std::nullopt : std::optional<float>(std::strtof(v.c_str(), nullptr));
}

inline int integer_or(const char* name, int fallback) { return integer(name).value_or(fallback); }
inline float floating_or(const char* name, float fallback) { return floating(name).value_or(fallback); }

inline std::optional<bool> flag(const char* name) {
  const std::string v = os::env_var(name);
  if (v.empty()) return std::nullopt;
  return std::atoi(v.c_str()) != 0;
}

}
