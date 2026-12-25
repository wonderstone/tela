#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__CUDACC__) || defined(TELA_HAS_CUDA)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace h3::drama3 {

constexpr std::uint32_t k_gguf_magic = 0x46554747u;  // "GGUF" little-endian
constexpr std::uint32_t k_gguf_version_v3 = 3u;
constexpr std::uint64_t k_gguf_default_alignment_bytes = 32u;
constexpr std::uint64_t k_gguf_max_alignment_bytes = std::uint64_t(1u) << 20;
constexpr std::uint64_t k_gguf_max_tensor_count = 1000000u;
constexpr std::uint64_t k_gguf_max_kv_count = 1000000u;
constexpr std::size_t k_gguf_max_string_bytes = std::size_t(64u) << 20;
constexpr int k_gguf_max_array_depth = 8;
constexpr std::uint32_t k_gguf_max_dims = 8u;

constexpr int k_qk_k = 256;
constexpr int k_qk8_0 = 32;
constexpr int k_q4_k_scales_bytes = 12;
constexpr int k_q4_k_qs_bytes = k_qk_k / 2;
constexpr int k_q6_k_ql_bytes = k_qk_k / 2;
constexpr int k_q6_k_qh_bytes = k_qk_k / 4;
constexpr int k_q6_k_scales_count = k_qk_k / 16;

// GGML tensor type IDs relevant to Fish Audio Drama 3 Q4_K_M checkpoints.
enum class TensorType : std::uint32_t {
  f32 = 0,
  f16 = 1,
  q8_0 = 8,
  q4_k = 12,
  q5_k = 13,
  q6_k = 14,
  bf16 = 30,
};

enum class MetadataType : std::uint32_t {
  uint8 = 0,
  int8 = 1,
  uint16 = 2,
  int16 = 3,
  uint32 = 4,
  int32 = 5,
  float32 = 6,
  boolean = 7,
  string = 8,
  array = 9,
  uint64 = 10,
  int64 = 11,
  float64 = 12,
};

struct BlockQ8_0 {
  std::uint16_t d;
  std::int8_t qs[k_qk8_0];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

struct BlockQ4K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[k_q4_k_scales_bytes];
  std::uint8_t qs[k_q4_k_qs_bytes];
};
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K must be 144 bytes");

using block_q4_k = BlockQ4K;

struct BlockQ5K {
  std::uint16_t d;
  std::uint16_t dmin;
  std::uint8_t scales[k_q4_k_scales_bytes];
  std::uint8_t qh[k_qk_k / 8];
  std::uint8_t qs[k_qk_k / 2];
};
static_assert(sizeof(BlockQ5K) == 176, "BlockQ5K must be 176 bytes");

struct BlockQ6K {
  std::uint8_t ql[k_q6_k_ql_bytes];
  std::uint8_t qh[k_q6_k_qh_bytes];
  std::int8_t scales[k_q6_k_scales_count];
  std::uint16_t d;
};
static_assert(sizeof(BlockQ6K) == 210, "BlockQ6K must be 210 bytes");

using block_q6_k = BlockQ6K;

struct MetadataValue {
  MetadataType type = MetadataType::uint8;
  std::string str_val;
  std::int64_t i64_val = 0;
  std::uint64_t u64_val = 0;
  double f64_val = 0.0;
  bool bool_val = false;
  MetadataType array_elem_type = MetadataType::uint8;
  std::uint64_t array_count = 0;
  std::size_t array_data_offset_bytes = 0;
};

struct TensorDesc {
  std::string name;
  std::vector<std::int64_t> ggml_dims;  // inner-first [ne0, ne1, ...]
  std::vector<std::int64_t> shape;      // row-major outer-first [..., ne1, ne0]
  TensorType type = TensorType::f32;
  std::uint64_t offset_bytes = 0;
  std::size_t size_bytes = 0;
  const std::byte* data = nullptr;

  std::uint64_t numel() const;
};

struct ExpertRawSlice {
  const std::byte* data = nullptr;
  std::size_t size_bytes = 0;
  TensorType type = TensorType::q4_k;
  std::int64_t rows = 0;
  std::int64_t cols = 0;
  int expert_index = 0;
};

class MappedFileView {
 public:
  MappedFileView() = default;
  explicit MappedFileView(const std::filesystem::path& path);
  ~MappedFileView() noexcept;

  MappedFileView(MappedFileView&& other) noexcept;
  MappedFileView& operator=(MappedFileView&& other) noexcept;
  MappedFileView(const MappedFileView&) = delete;
  MappedFileView& operator=(const MappedFileView&) = delete;

  const std::byte* data() const noexcept { return data_; }
  std::size_t size_bytes() const noexcept { return size_bytes_; }
  bool empty() const noexcept { return size_bytes_ == 0; }

 private:
  void close() noexcept;

  const std::byte* data_ = nullptr;
  std::size_t size_bytes_ = 0;
#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#endif
};

// Tensor type inspection helpers.
bool is_supported_tensor_type(std::uint32_t raw_type) noexcept;
std::string_view tensor_type_name(TensorType type) noexcept;
std::size_t block_elems(TensorType type);
std::size_t block_bytes(TensorType type);
std::size_t compute_tensor_bytes(TensorType type, const std::vector<std::int64_t>& ggml_dims);

// IEEE-754 binary16 / bfloat16 conversion helpers (host reference).
float fp16_to_fp32(std::uint16_t bits) noexcept;
std::uint16_t fp32_to_fp16(float value) noexcept;
float bf16_to_fp32(std::uint16_t bits) noexcept;
std::uint16_t fp32_to_bf16(float value) noexcept;

// Q4_K 6-bit scale/min packing and unpacking (sub-block index j in [0, 7]).
void unpack_scale_min_k4(int sub_block, const std::uint8_t scales[k_q4_k_scales_bytes],
                         std::uint8_t& out_scale, std::uint8_t& out_min) noexcept;
void pack_scales_mins_k4(const std::uint8_t scales[8], const std::uint8_t mins[8],
                         std::uint8_t out_packed[k_q4_k_scales_bytes]) noexcept;

// Exact CPU block and tensor dequantizers.
void dequant_q8_0_block_fp32(const BlockQ8_0& block, float* dst) noexcept;
void dequant_q8_0_block_fp16(const BlockQ8_0& block, std::uint16_t* dst) noexcept;
void dequant_q8_0_to_fp32(const BlockQ8_0* blocks, std::size_t num_blocks, float* dst);
void dequant_q8_0_to_fp16(const BlockQ8_0* blocks, std::size_t num_blocks, std::uint16_t* dst);

void dequant_q4_k_block_fp32(const BlockQ4K& block, float* dst) noexcept;
void dequant_q4_k_block_fp16(const BlockQ4K& block, std::uint16_t* dst) noexcept;
void dequant_q4_k_to_fp32(const BlockQ4K* blocks, std::size_t num_blocks, float* dst);
void dequant_q4_k_to_fp16(const BlockQ4K* blocks, std::size_t num_blocks, std::uint16_t* dst);

void dequant_q6_k_block_fp32(const BlockQ6K& block, float* dst) noexcept;
void dequant_q6_k_block_fp16(const BlockQ6K& block, std::uint16_t* dst) noexcept;
void dequant_q6_k_to_fp32(const BlockQ6K* blocks, std::size_t num_blocks, float* dst);
void dequant_q6_k_to_fp16(const BlockQ6K* blocks, std::size_t num_blocks, std::uint16_t* dst);

void dequant_to_fp32(TensorType type, const std::byte* src, std::size_t numel, float* dst);
void dequant_to_fp16(TensorType type, const std::byte* src, std::size_t numel, std::uint16_t* dst);

// Exact CPU reference matrix-vector multiplies: y[rows] = W[rows, cols] * x[cols].
void matvec_q8_0_fp32(const BlockQ8_0* weights, const float* x, float* y, int rows, int cols);
void matvec_q4_k_fp32(const BlockQ4K* weights, const float* x, float* y, int rows, int cols);
void matvec_tensor_fp32(TensorType type, const std::byte* weights, const float* x, float* y,
                        int rows, int cols);

// Lightweight persistent thread pool for deterministic row-parallel CPU matvec.
class Drama3ThreadPool {
 public:
  explicit Drama3ThreadPool(int num_threads = 0);
  ~Drama3ThreadPool() noexcept;
  Drama3ThreadPool(const Drama3ThreadPool&) = delete;
  Drama3ThreadPool& operator=(const Drama3ThreadPool&) = delete;

  int num_threads() const noexcept { return num_threads_; }
  static int resolve_thread_count(int requested);

  void parallel_for_rows(int rows, const void* ctx, void (*fn)(const void*, int, int));

 private:
  void worker_loop(int worker_idx);

  int num_threads_ = 1;
  std::vector<std::thread> workers_;
  std::mutex dispatch_mu_;
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::uint64_t generation_ = 0;
  bool stop_ = false;
  int remaining_ = 0;
  int total_rows_ = 0;
  int total_chunks_ = 0;
  const void* task_ctx_ = nullptr;
  void (*task_fn_)(const void*, int, int) = nullptr;
  std::exception_ptr first_error_;
};

// Row-parallel CPU matvec (parallelizes across rows when rows >= 256 and threads > 1).
// Bit-for-bit identical to single-threaded matvec_tensor_fp32.
void matvec_tensor_fp32_mt(TensorType type, const std::byte* weights, const float* x, float* y,
                           int rows, int cols, Drama3ThreadPool* pool);
void matvec_tensor_fp32_mt(TensorType type, const std::byte* weights, const float* x, float* y,
                           int rows, int cols, int threads);

// Strict bounds-checked GGUF v3 weight store for Fish Audio Drama 3 (consumed by M1 MoE & M3 MTP).
class Drama3WeightStore {
 public:
  Drama3WeightStore() = default;
  explicit Drama3WeightStore(const std::filesystem::path& path);

  static Drama3WeightStore open(const std::filesystem::path& path);
  static Drama3WeightStore from_buffer(std::vector<std::byte> owned_bytes);
  static Drama3WeightStore from_view(const std::byte* data, std::size_t size_bytes);

  std::uint32_t version() const noexcept { return version_; }
  std::uint64_t alignment_bytes() const noexcept { return alignment_bytes_; }
  std::size_t data_offset_bytes() const noexcept { return data_offset_bytes_; }
  std::size_t file_size_bytes() const noexcept { return buffer_size_bytes_; }
  std::size_t tensor_count() const noexcept { return tensors_.size(); }
  std::size_t kv_count() const noexcept { return metadata_.size(); }

  bool has_metadata(std::string_view key) const;
  std::optional<std::string> metadata_string(std::string_view key) const;
  std::optional<std::uint64_t> metadata_u64(std::string_view key) const;
  std::optional<std::int64_t> metadata_i64(std::string_view key) const;
  std::optional<double> metadata_f64(std::string_view key) const;
  std::optional<bool> metadata_bool(std::string_view key) const;
  std::optional<std::vector<std::string>> metadata_string_array(std::string_view key) const;
  const MetadataValue* find_metadata(std::string_view key) const;

  const std::vector<TensorDesc>& tensors() const noexcept { return tensors_; }
  const TensorDesc* find_tensor(std::string_view name) const noexcept;
  const TensorDesc& require_tensor(std::string_view name) const;

  std::vector<float> read_tensor_fp32(std::string_view name) const;
  void read_tensor_fp32(std::string_view name, float* dst, std::size_t dst_elems) const;
  void read_tensor_fp32(const TensorDesc&, float*, std::size_t) const = delete;
  void read_tensor_row_fp32(std::string_view name, std::int64_t row_index, float* dst,
                            std::size_t dst_elems) const;

  std::vector<std::uint16_t> read_tensor_fp16(std::string_view name) const;
  void read_tensor_fp16(std::string_view name, std::uint16_t* dst, std::size_t dst_elems) const;
  void read_tensor_fp16(const TensorDesc&, std::uint16_t*, std::size_t) const = delete;

  // Zero-copy raw byte view for a single expert slice of a packed 3D [E, R, C] or 2D [E, C] tensor.
  ExpertRawSlice find_expert_raw_slice(std::string_view tensor_name, int expert_index) const;

  // Dequantize a single expert slice of a packed MoE tensor directly to FP32 or FP16.
  std::vector<float> read_expert_slice(std::string_view tensor_name, int expert_index) const;
  void read_expert_slice(std::string_view tensor_name, int expert_index, float* dst, std::size_t dst_elems) const;
  std::vector<std::uint16_t> read_expert_slice_fp16(std::string_view tensor_name, int expert_index) const;

 private:
  void parse_gguf_v3(const std::byte* data, std::size_t size_bytes);
  void verify_owned_tensor(const TensorDesc& desc) const;

  MappedFileView mapped_file_;
  std::vector<std::byte> owned_buffer_;
  const std::byte* buffer_data_ = nullptr;
  std::size_t buffer_size_bytes_ = 0;

  std::uint32_t version_ = 0;
  std::uint64_t alignment_bytes_ = k_gguf_default_alignment_bytes;
  std::size_t data_offset_bytes_ = 0;
  std::unordered_map<std::string, MetadataValue> metadata_;
  std::vector<TensorDesc> tensors_;
  std::unordered_map<std::string, std::size_t> tensor_index_;
};

#if defined(__CUDACC__) || defined(TELA_HAS_CUDA)
// SM86 CUDA dequantization & warp-cooperative Q8_0 / Q4_K matvec entrypoints (implemented in gguf_q4km.cu).
void cuda_dequant_q8_0_fp32(const BlockQ8_0* d_blocks, std::size_t num_blocks, float* d_dst, cudaStream_t stream);
void cuda_dequant_q4_k_fp32(const BlockQ4K* d_blocks, std::size_t num_blocks, float* d_dst, cudaStream_t stream);
void cuda_dequant_q4_k_fp16(const BlockQ4K* d_blocks, std::size_t num_blocks, __half* d_dst, cudaStream_t stream);
void cuda_dequant_q6_k_fp32(const BlockQ6K* d_blocks, std::size_t num_blocks, float* d_dst, cudaStream_t stream);
void cuda_dequant_q6_k_fp16(const BlockQ6K* d_blocks, std::size_t num_blocks, __half* d_dst, cudaStream_t stream);
void cuda_matvec_q8_0_fp32(const BlockQ8_0* d_weights, const float* d_x, float* d_y, int rows, int cols,
                           cudaStream_t stream);
void cuda_matvec_q4_k_fp32(const BlockQ4K* d_weights, const float* d_x, float* d_y, int rows, int cols,
                           cudaStream_t stream);
#endif

}  // namespace h3::drama3
