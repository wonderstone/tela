#include "models/vae/video/crisp.h"

#include "models/vae/video/crisp_kernels.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace h3::vae::crisp {
namespace {

constexpr int k_ffn_rows = 8192, k_piece_frames = 4, k_block_frames_max = 4 * k_block - k_trim;
constexpr int k_q_groups = 16, k_h_groups = 8, k_h_ch = 24, k_f_ch = 16, k_f_expand = 32, k_anchor_groups = 32;
constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;

std::unique_ptr<Pinned> pin(std::size_t bytes, const char* label) {
  const std::size_t avail = os::host_mem_available_bytes();
  if (avail > 0 && bytes > avail)
    throw std::runtime_error(std::string(label) + ": need " + std::to_string(bytes) + " pinned host bytes, only " +
                             std::to_string(avail) + " available");
  return std::make_unique<Pinned>(bytes);
}

struct Linear {
  bf16 *w = nullptr, *b = nullptr;
  int n = 0, k = 0;
};

Linear carve_linear(Bump& b, int n, int k, bool has_bias = true) {
  Linear l{b.alloc<bf16>(std::size_t(n) * k), nullptr, n, k};
  if (has_bias) l.b = b.alloc<bf16>(std::size_t(n));
  return l;
}

struct Layer {
  bf16 *norm1 = nullptr, *scale1 = nullptr, *norm2 = nullptr, *scale2 = nullptr;
  Linear qkv, out, w1, w2;
};

struct DenseBlock {
  Linear conv, mix;
  bf16 *gn_w = nullptr, *gn_b = nullptr;
  int groups = 0, dil = 1;
};

struct DwBlock {
  Linear dw, pw1, pw2;
  bf16* tdw = nullptr;
};

struct Statics {
  Linear post_q, x_emb, proj_out;
  bf16 *reg = nullptr, *norm_out_w = nullptr, *norm_out_b = nullptr;
  Linear k_proj, a_proj;
  bf16* query = nullptr;
  std::array<Linear, 3> a_conv;
  std::array<bf16*, 3> a_gn_w{}, a_gn_b{};
  std::array<Linear, 2> tap_gate, tap_up;
  Linear detail_in, rgb_q, up_h, rgb_h, up_f, rgb_f, out_conv;
  std::vector<DenseBlock> q_blocks, h_blocks;
  std::vector<DwBlock> f_blocks;
};

DenseBlock carve_dense(Bump& b, int channels, int groups, int dil) {
  DenseBlock d;
  d.conv = carve_linear(b, channels, channels * 9);
  d.mix = carve_linear(b, channels, channels * 3);
  d.gn_w = b.alloc<bf16>(std::size_t(channels));
  d.gn_b = b.alloc<bf16>(std::size_t(channels));
  d.groups = groups, d.dil = dil;
  return d;
}

void carve_anchor(Bump& b, Statics& s) {
  s.k_proj = carve_linear(b, k_anchor_heads * k_anchor_key, k_dim, false);
  s.query = b.alloc<bf16>(std::size_t(k_anchor_heads) * k_anchor_key);
  s.a_proj = carve_linear(b, k_anchor_ch, k_anchor_feat);
  for (int i = 0; i < 3; ++i) {
    s.a_conv[std::size_t(i)] = carve_linear(b, k_anchor_ch, k_anchor_ch * 9);
    s.a_gn_w[std::size_t(i)] = b.alloc<bf16>(k_anchor_ch);
    s.a_gn_b[std::size_t(i)] = b.alloc<bf16>(k_anchor_ch);
  }
  for (int i = 0; i < 2; ++i) {
    s.tap_gate[std::size_t(i)] = carve_linear(b, k_anchor_ch, k_dim + k_anchor_ch);
    s.tap_up[std::size_t(i)] = carve_linear(b, k_dim, k_anchor_ch);
  }
}

void carve_detail(Bump& b, Statics& s, const Config& c) {
  s.detail_in = carve_linear(b, k_detail_in, k_dim);
  s.rgb_q = carve_linear(b, k_detail_ch, 3);
  for (int d : c.q_dil) s.q_blocks.push_back(carve_dense(b, k_detail_ch, k_q_groups, d));
  s.up_h = carve_linear(b, 4 * k_h_ch, k_detail_ch);
  s.rgb_h = carve_linear(b, k_h_ch, 3);
  for (int i = 0; i < 2; ++i) s.h_blocks.push_back(carve_dense(b, k_h_ch, k_h_groups, 1));
  s.up_f = carve_linear(b, 4 * k_f_ch, k_h_ch);
  s.rgb_f = carve_linear(b, k_f_ch, 3);
  for (int i = 0; i < c.f_depth; ++i) {
    DwBlock f;
    f.dw = carve_linear(b, k_f_ch, 9);
    f.tdw = b.alloc<bf16>(3 * k_f_ch);
    f.pw1 = carve_linear(b, k_f_expand, k_f_ch);
    f.pw2 = carve_linear(b, k_f_ch, k_f_expand);
    s.f_blocks.push_back(f);
  }
  s.out_conv = carve_linear(b, 3, k_f_ch * 9);
}

Statics carve_statics(Bump& b, const Config& c) {
  Statics s;
  s.post_q = carve_linear(b, k_latent, k_latent);
  s.x_emb = carve_linear(b, k_dim, k_latent);
  s.reg = b.alloc<bf16>(std::size_t(k_registers) * k_dim);
  s.norm_out_w = b.alloc<bf16>(k_dim);
  s.norm_out_b = b.alloc<bf16>(k_dim);
  s.proj_out = carve_linear(b, k_proj_out, k_dim);
  if (c.use_anchor) carve_anchor(b, s);
  if (c.use_detail) carve_detail(b, s, c);
  return s;
}

Layer carve_layer(Bump& b) {
  Layer l;
  l.norm1 = b.alloc<bf16>(k_dim);
  l.scale1 = b.alloc<bf16>(k_dim);
  l.norm2 = b.alloc<bf16>(k_dim);
  l.scale2 = b.alloc<bf16>(k_dim);
  l.qkv = carve_linear(b, k_qkv_dim, k_dim);
  l.out = carve_linear(b, k_dim, k_dim);
  l.w1 = carve_linear(b, 2 * k_ff_half, k_dim);
  l.w2 = carve_linear(b, k_dim, k_ff_half);
  return l;
}

using Shape = std::vector<std::int64_t>;

std::string shape_text(const Shape& s) {
  std::string out = "[";
  for (std::size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
  return out + "]";
}

// post_quant_conv may be saved as Linear [24, 24] or as a 1x1(x1) conv [24, 24, 1, ...]; crispvae.py reshapes it.
bool squeezes_to(const Shape& got, const Shape& want) {
  if (got.size() < want.size() || !std::equal(want.begin(), want.end(), got.begin())) return false;
  return std::all_of(got.begin() + std::ptrdiff_t(want.size()), got.end(), [](std::int64_t d) { return d == 1; });
}

// Every tensor is checked against the exact torch parameter shape of crispvae.py before a byte is copied.
struct Loader {
  const Safetensors& st;

  std::string key(const std::string& name) const {
    if (st.has(name)) return name;
    if (const std::string p = "decoder." + name; st.has(p)) return p;
    throw std::runtime_error("crispvae: checkpoint has no tensor " + name);
  }

  void tensor(const std::string& name, bf16* dst, const Shape& want, bool squeeze = false) const {
    const std::string k = key(name);
    const TensorView& v = st.at(k);
    if (v.dtype == Dtype::i8)
      throw std::runtime_error("crispvae: " + k + " is int8 (ConvRot); only the bf16 checkpoint decodes natively so far");
    if (squeeze ? !squeezes_to(v.shape, want) : v.shape != want)
      throw std::runtime_error("crispvae: " + k + " has shape " + shape_text(v.shape) + ", expected " +
                               shape_text(want) + (squeeze ? " (trailing 1s allowed)" : ""));
    std::size_t count = 1;
    for (std::int64_t d : want) count *= std::size_t(d);
    read_into(st, k, dst, count);
  }

  void bias(const std::string& name, const Linear& l) const {
    if (l.b) tensor(name + ".bias", l.b, {l.n});
  }

  // nn.Linear: weight [n, k].
  void fc(const std::string& name, const Linear& l) const {
    tensor(name + ".weight", l.w, {l.n, l.k});
    bias(name, l);
  }

  // nn.Conv2d with a kxk kernel carved as n x (cin * k * k): weight [n, cin, k, k] (depthwise: cin = 1).
  void conv(const std::string& name, const Linear& l, int k) const {
    tensor(name + ".weight", l.w, {l.n, l.k / (k * k), k, k});
    bias(name, l);
  }

  void dense(const std::string& name, const DenseBlock& d) const {
    conv(name + ".conv", d.conv, 3);
    conv(name + ".tconv.mix", d.mix, 1);
    tensor(name + ".norm.weight", d.gn_w, {d.conv.n});
    tensor(name + ".norm.bias", d.gn_b, {d.conv.n});
  }
};

void load_anchor(const Loader& ld, const Statics& s) {
  ld.fc("anchor.k_proj", s.k_proj);
  ld.tensor("anchor.query", s.query, {k_anchor_heads, k_anchor_key});
  ld.fc("anchor.proj", s.a_proj);
  for (int i = 0; i < 3; ++i) {
    const std::string n = std::to_string(i);
    ld.conv("anchor.convs." + n, s.a_conv[std::size_t(i)], 3);
    ld.tensor("anchor.norms." + n + ".weight", s.a_gn_w[std::size_t(i)], {k_anchor_ch});
    ld.tensor("anchor.norms." + n + ".bias", s.a_gn_b[std::size_t(i)], {k_anchor_ch});
  }
  for (int i = 0; i < 2; ++i) {
    ld.fc("tap_gate." + std::to_string(i), s.tap_gate[std::size_t(i)]);
    ld.fc("tap_up." + std::to_string(i), s.tap_up[std::size_t(i)]);
  }
}

void load_detail(const Loader& ld, const Statics& s) {
  ld.fc("detail.detail_in", s.detail_in);
  ld.conv("detail.rgb_q_proj", s.rgb_q, 1);
  for (std::size_t i = 0; i < s.q_blocks.size(); ++i) ld.dense("detail.q_blocks." + std::to_string(i), s.q_blocks[i]);
  ld.conv("detail.up_h", s.up_h, 1);
  ld.conv("detail.rgb_h_proj", s.rgb_h, 1);
  for (std::size_t i = 0; i < s.h_blocks.size(); ++i) ld.dense("detail.h_blocks." + std::to_string(i), s.h_blocks[i]);
  ld.conv("detail.up_f", s.up_f, 1);
  ld.conv("detail.rgb_f_proj", s.rgb_f, 1);
  for (std::size_t i = 0; i < s.f_blocks.size(); ++i) {
    const std::string p = "detail.f_blocks." + std::to_string(i);
    ld.conv(p + ".dw", s.f_blocks[i].dw, 3);
    ld.tensor(p + ".tdw.w", s.f_blocks[i].tdw, {3, k_f_ch, 1, 1});
    ld.conv(p + ".pw1", s.f_blocks[i].pw1, 1);
    ld.conv(p + ".pw2", s.f_blocks[i].pw2, 1);
  }
  ld.conv("detail.out_conv", s.out_conv, 3);
}

void load_statics(const Loader& ld, const Statics& s, const Config& c) {
  ld.tensor("post_quant_conv.weight", s.post_q.w, {s.post_q.n, s.post_q.k}, true);
  ld.bias("post_quant_conv", s.post_q);
  ld.fc("x_embedder", s.x_emb);
  ld.tensor("register_tokens", s.reg, {1, k_registers, k_dim});
  ld.tensor("norm_out.weight", s.norm_out_w, {k_dim});
  ld.tensor("norm_out.bias", s.norm_out_b, {k_dim});
  ld.fc("proj_out", s.proj_out);
  if (c.use_anchor) load_anchor(ld, s);
  if (c.use_detail) load_detail(ld, s);
}

void load_layer(const Loader& ld, const Layer& l, int index) {
  const std::string p = "blocks." + std::to_string(index);
  ld.tensor(p + ".norm1.weight", l.norm1, {k_dim});
  ld.tensor(p + ".scale1", l.scale1, {k_dim});
  ld.tensor(p + ".norm2.weight", l.norm2, {k_dim});
  ld.tensor(p + ".scale2", l.scale2, {k_dim});
  ld.fc(p + ".attn.to_qkv", l.qkv);
  ld.fc(p + ".attn.to_out", l.out);
  ld.fc(p + ".ff.w1", l.w1);
  ld.fc(p + ".ff.w2", l.w2);
}

struct Event {
  cudaEvent_t ev = nullptr;
  Event() { CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); }
  ~Event() { if (ev) cudaEventDestroy(ev); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};

struct SideStream {
  cudaStream_t s = nullptr;
  SideStream() { CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~SideStream() { if (s) { gpu::drain_teardown(s); cudaStreamDestroy(s); } }
  SideStream(const SideStream&) = delete;
  SideStream& operator=(const SideStream&) = delete;
};

struct DrainGuard {
  cudaStream_t s = nullptr;
  bool synced = false;
  ~DrainGuard() { if (!synced) gpu::drain_teardown(s); }
};

struct Dims {
  int ffn_rows = 0, piece = k_piece_frames;
  long long px4 = 0, px8 = 0, px16 = 0;
};

Dims dims_of(const Geometry& g) {
  Dims d;
  d.ffn_rows = std::min(k_ffn_rows, g.slot_rows);
  d.px4 = 16LL * g.HW, d.px8 = 64LL * g.HW, d.px16 = 256LL * g.HW;
  return d;
}

struct Scratch {
  std::byte* weights = nullptr;
  void* blas_ws = nullptr;
  float* z = nullptr;
  bf16 *x = nullptr, *qkv_ring = nullptr, *attn_ring = nullptr, *h = nullptr, *anchor = nullptr;
  std::array<std::int32_t*, 2> src{}, dst{}, segs{};
  std::array<float*, 2> rope{};
  bf16 *pq = nullptr, *kk = nullptr, *feat = nullptr, *a_tmp = nullptr, *col = nullptr;
  float* logits = nullptr;
  float2* gstats = nullptr;
  bf16 *pack_qkv = nullptr, *pack_out = nullptr, *ffn_h1 = nullptr, *ffn_h2 = nullptr, *ffn_o = nullptr;
  bf16 *u = nullptr, *proj = nullptr, *dq = nullptr, *base = nullptr, *qd = nullptr;
  bf16 *xq = nullptr, *cq = nullptr, *yq = nullptr, *xh = nullptr, *ch = nullptr, *yh = nullptr;
  bf16 *xf = nullptr, *df = nullptr, *delta = nullptr;
  float2* stats = nullptr;
  std::vector<bf16*> sq, sh, sf;
  std::uint8_t* out_u8 = nullptr;
  float* out_f32 = nullptr;
};

struct Sizes {
  std::size_t weights_bytes = 0;
  const Config* cfg = nullptr;
};

void carve_tables(Bump& b, const Geometry& g, Scratch& s) {
  for (std::size_t p = 0; p < 2; ++p) {
    s.src[p] = b.alloc<std::int32_t>(g.parity[p].src.size());
    s.dst[p] = b.alloc<std::int32_t>(g.parity[p].dst.size());
    s.segs[p] = b.alloc<std::int32_t>(g.parity[p].segs.size());
    s.rope[p] = b.alloc<float>(k_rope_table);
  }
}

void carve_init_phase(Bump& b, const Geometry& g, const Config& c, Scratch& s) {
  const std::size_t tok = std::size_t(g.T) * g.HW;
  s.pq = b.alloc<bf16>(tok * k_latent);
  if (!c.use_anchor) return;
  s.kk = b.alloc<bf16>(tok * k_anchor_heads * k_anchor_key);
  s.logits = b.alloc<float>(tok * k_anchor_heads);
  s.feat = b.alloc<bf16>(std::size_t(g.HW) * k_anchor_feat);
  s.a_tmp = b.alloc<bf16>(std::size_t(g.HW) * k_anchor_ch);
  s.col = b.alloc<bf16>(std::size_t(g.HW) * k_anchor_ch * 9);
  s.gstats = b.alloc<float2>(k_anchor_groups);
}

void carve_layer_phase(Bump& b, const Geometry& g, const Dims& d, Scratch& s) {
  s.pack_qkv = b.alloc<bf16>(std::size_t(g.max_pack_rows) * k_qkv_dim);
  s.pack_out = b.alloc<bf16>(std::size_t(g.max_pack_rows) * k_dim);
  s.ffn_h1 = b.alloc<bf16>(std::size_t(d.ffn_rows) * 2 * k_ff_half);
  s.ffn_h2 = b.alloc<bf16>(std::size_t(d.ffn_rows) * k_ff_half);
  s.ffn_o = b.alloc<bf16>(std::size_t(d.ffn_rows) * k_dim);
}

void carve_head_phase(Bump& b, const Geometry& g, const Config& c, const Dims& d, bool need_f32, Scratch& s) {
  const std::size_t tok = std::size_t(k_block) * g.HW, fmax = k_block_frames_max, p = std::size_t(d.piece);
  s.u = b.alloc<bf16>(tok * k_dim);
  s.proj = b.alloc<bf16>(tok * k_proj_out);
  s.base = b.alloc<bf16>(fmax * 3 * d.px16);
  s.out_u8 = b.alloc<std::uint8_t>(fmax * d.px16 * 3);
  if (need_f32) s.out_f32 = b.alloc<float>(fmax * d.px16 * 3);
  if (!c.use_detail) return;
  s.dq = b.alloc<bf16>(tok * k_detail_in);
  s.qd = b.alloc<bf16>(fmax * k_detail_ch * d.px4);
  for (bf16** q : {&s.xq, &s.cq, &s.yq}) *q = b.alloc<bf16>(p * k_detail_ch * d.px4);
  for (bf16** q : {&s.xh, &s.ch, &s.yh}) *q = b.alloc<bf16>(p * k_h_ch * d.px8);
  for (bf16** q : {&s.xf, &s.df}) *q = b.alloc<bf16>(p * k_f_ch * d.px16);
  s.delta = b.alloc<bf16>(p * 3 * d.px16);
  s.stats = b.alloc<float2>(p * k_q_groups);
  for (std::size_t i = 0; i < c.q_dil.size(); ++i) s.sq.push_back(b.alloc<bf16>(2 * k_detail_ch * d.px4));
  for (int i = 0; i < 2; ++i) s.sh.push_back(b.alloc<bf16>(2 * k_h_ch * d.px8));
  for (int i = 0; i < c.f_depth; ++i) s.sf.push_back(b.alloc<bf16>(2 * k_f_ch * d.px16));
}

Scratch carve_scratch(Bump& b, const Sizes& sz, const Geometry& g, bool need_f32) {
  const Config& c = *sz.cfg;
  const Dims d = dims_of(g);
  Scratch s;
  s.weights = b.alloc<std::byte>(sz.weights_bytes);
  s.blas_ws = b.alloc<std::byte>(k_blas_ws_bytes);
  s.z = b.alloc<float>(std::size_t(k_latent) * g.T * g.HW);
  s.x = b.alloc<bf16>(std::size_t(g.rows) * k_dim);
  s.qkv_ring = b.alloc<bf16>(std::size_t(k_ring) * g.slot_rows * k_qkv_dim);
  s.attn_ring = b.alloc<bf16>(std::size_t(k_ring) * g.slot_rows * k_dim);
  s.h = b.alloc<bf16>(std::size_t(g.slot_rows) * k_dim);
  if (c.use_anchor) s.anchor = b.alloc<bf16>(std::size_t(g.HW) * k_anchor_ch);
  carve_tables(b, g, s);
  Bump init = b.fork(), layers = b.fork(), heads = b.fork();
  carve_init_phase(init, g, c, s);
  carve_layer_phase(layers, g, d, s);
  carve_head_phase(heads, g, c, d, need_f32, s);
  b.take_max(init);
  b.take_max(layers);
  b.take_max(heads);
  return s;
}

class Stager {
 public:
  Stager(std::byte* pinned, std::size_t slot_bytes) : base_(pinned), slot_bytes_(slot_bytes) {}

  void push(std::uint8_t* dst, const std::uint8_t* dev, std::size_t bytes, cudaStream_t stream) {
    if (bytes > slot_bytes_) throw std::runtime_error("crispvae: block output exceeds the staging slot");
    flush(slot_);
    CUDA_CHECK(cudaMemcpyAsync(base_ + std::size_t(slot_) * slot_bytes_, dev, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(pend_[slot_].done.ev, stream));
    pend_[slot_].dst = dst, pend_[slot_].bytes = bytes, pend_[slot_].busy = true;
    slot_ ^= 1;
  }

  void flush_all() { flush(0); flush(1); }

 private:
  struct Pending {
    Event done;
    std::uint8_t* dst = nullptr;
    std::size_t bytes = 0;
    bool busy = false;
  };
  void flush(int i) {
    if (!pend_[i].busy) return;
    CUDA_CHECK(cudaEventSynchronize(pend_[i].done.ev));
    std::memcpy(pend_[i].dst, base_ + std::size_t(i) * slot_bytes_, pend_[i].bytes);
    pend_[i].busy = false;
  }
  std::byte* base_ = nullptr;
  std::size_t slot_bytes_ = 0;
  Pending pend_[2];
  int slot_ = 0;
};

}

struct Decoder::Impl {
  Config cfg;
  std::size_t vram_budget = 0, static_bytes = 0, layer_bytes = 0, layers_off = 0;
  std::unique_ptr<Pinned> weights;
  mutable std::unique_ptr<Pinned> io;
  mutable std::unique_ptr<Geometry> geo;

  std::size_t weights_bytes() const { return layers_off + std::size_t(cfg.layers) * layer_bytes; }
  Sizes sizes() const { return {weights_bytes(), &cfg}; }

  const Geometry& geometry(int T, int H, int W) const {
    if (!geo || geo->T != T || geo->H != H || geo->W != W) geo = std::make_unique<Geometry>(build_geometry(T, H, W));
    return *geo;
  }

  // Arena bytes one decode needs (weights stay resident in the arena next to the scratch), held to vram_budget.
  // No tiled fallback exists, so an over-budget decode fails before the arena grows.
  std::size_t arena_bytes(const Geometry& g, bool with_f32) const {
    Bump b = Bump::measure();
    carve_scratch(b, sizes(), g, with_f32);
    const std::size_t need = b.bytes();
    if (vram_budget == 0 || need <= vram_budget) return need;
    auto mib = [](std::size_t bytes) { return std::to_string((bytes + (std::size_t(1) << 20) - 1) >> 20); };
    throw std::runtime_error("crispvae: decoding latent " + std::to_string(g.T) + "x" + std::to_string(g.H) + "x" +
                             std::to_string(g.W) + " needs " + std::to_string(need) + " bytes (" + mib(need) +
                             " MiB: " + mib(weights_bytes()) + " MiB weights + " + mib(need - weights_bytes()) +
                             " MiB scratch) but the VRAM budget is " + std::to_string(vram_budget) + " bytes (" +
                             mib(vram_budget) + " MiB)");
  }

  std::byte* ensure_io(std::size_t slot_bytes) const {
    if (!io || io->size() < 2 * slot_bytes) {
      io.reset();
      io = pin(2 * slot_bytes, "crispvae output staging");
    }
    return io->data();
  }
};

namespace {

struct Run {
  const Decoder::Impl& m;
  const Config& cfg;
  const Geometry& g;
  const Scratch& s;
  const Dims d;
  cudaStream_t stream;
  Statics st;
  std::unique_ptr<Event[]> ready;
  SideStream h2d;
  Event start;
  bool primed = false;

  Run(const Decoder::Impl& impl, const Geometry& geo, const Scratch& scratch, cudaStream_t s_)
      : m(impl), cfg(impl.cfg), g(geo), s(scratch), d(dims_of(geo)), stream(s_),
        ready(std::make_unique<Event[]>(std::size_t(impl.cfg.layers))) {
    Bump sb = Bump::over(s.weights, m.static_bytes);
    st = carve_statics(sb, cfg);
  }

  Layer layer(int l) const {
    Bump lb = Bump::over(s.weights + m.layers_off + std::size_t(l) * m.layer_bytes, m.layer_bytes);
    return carve_layer(lb);
  }

  void gemm(const bf16* x, int m_rows, const Linear& l, bf16* y) const {
    linear::dense_gemm({.w = l.w, .x = x, .y = y, .bias = l.b, .m = m_rows, .n = l.n, .k = l.k,
                        .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F,
                        .workspace = s.blas_ws, .workspace_bytes = k_blas_ws_bytes},
                       stream);
  }

  void upload(const float* z) {
    const std::byte* host = m.weights->data();
    CUDA_CHECK(cudaMemcpyAsync(s.weights, host, m.static_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(start.ev, stream));
    CUDA_CHECK(cudaStreamWaitEvent(h2d.s, start.ev, 0));
    for (int l = 0; l < cfg.layers; ++l) {
      const std::size_t off = m.layers_off + std::size_t(l) * m.layer_bytes;
      CUDA_CHECK(cudaMemcpyAsync(s.weights + off, host + off, m.layer_bytes, cudaMemcpyHostToDevice, h2d.s));
      CUDA_CHECK(cudaEventRecord(ready[std::size_t(l)].ev, h2d.s));
    }
    for (std::size_t p = 0; p < 2; ++p) {
      const Parity& par = g.parity[p];
      CUDA_CHECK(cudaMemcpyAsync(s.src[p], par.src.data(), par.src.size() * 4, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(s.dst[p], par.dst.data(), par.dst.size() * 4, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(s.segs[p], par.segs.data(), par.segs.size() * 4, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(s.rope[p], par.rope.data(), sizeof(par.rope), cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(s.z, z, std::size_t(k_latent) * g.T * g.HW * sizeof(float), cudaMemcpyHostToDevice, stream));
  }

  void embed() {
    launch_embed_prep(s.z, g.T, g.HW, st.post_q.w, st.post_q.b, s.pq, stream);
    for (int b = 0; b < g.blocks; ++b) {
      const int tok = g.block_tokens(b);
      bf16* xb = s.x + std::size_t(g.starts[std::size_t(b)]) * k_dim;
      gemm(s.pq + std::size_t(b) * k_block * g.HW * k_latent, tok, st.x_emb, xb);
      CUDA_CHECK(cudaMemcpyAsync(xb + std::size_t(tok) * k_dim, st.reg, std::size_t(k_registers) * k_dim * sizeof(bf16),
                                 cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemsetAsync(xb + std::size_t(tok + k_registers) * k_dim, 0, k_dim * sizeof(bf16), stream));
    }
  }

  void anchor() {
    for (int b = 0; b < g.blocks; ++b)
      gemm(s.x + std::size_t(g.starts[std::size_t(b)]) * k_dim, g.block_tokens(b), st.k_proj,
           s.kk + std::size_t(b) * k_block * g.HW * k_anchor_heads * k_anchor_key);
    launch_anchor_logits(s.kk, st.query, g.T * g.HW, s.logits, stream);
    launch_anchor_softmax(s.logits, g.T, g.HW, stream);
    launch_anchor_stats(s.x, s.logits, g.T, g.HW, g.slot_rows, s.feat, stream);
    gemm(s.feat, g.HW, st.a_proj, s.anchor);
    const Layout l = nhwc(k_anchor_ch, g.HW);
    for (std::size_t i = 0; i < 3; ++i) {
      launch_im2col3(s.anchor, g.H, g.W, k_anchor_ch, s.col, stream);
      gemm(s.col, g.HW, st.a_conv[i], s.a_tmp);
      launch_group_stats(s.a_tmp, l, k_anchor_groups, s.gstats, stream);
      launch_group_silu_res(s.anchor, s.a_tmp, l, k_anchor_groups, s.gstats, st.a_gn_w[i], st.a_gn_b[i], stream);
    }
  }

  void tap(int i) const {
    const Linear& gate = st.tap_gate[std::size_t(i)];
    const Linear& up = st.tap_up[std::size_t(i)];
    bf16* gated = s.ffn_h2 + std::size_t(d.ffn_rows) * k_anchor_ch;
    for (int b = 0; b < g.blocks; ++b) {
      const int tok = g.block_tokens(b);
      for (int j = 0; j < tok; j += d.ffn_rows) {
        const int n = std::min(d.ffn_rows, tok - j);
        bf16* xr = s.x + std::size_t(g.starts[std::size_t(b)] + j) * k_dim;
        launch_tap_concat(xr, s.anchor, n, j % g.HW, g.HW, s.ffn_h1, stream);
        gemm(s.ffn_h1, n, gate, s.ffn_h2);
        launch_tap_gate(s.ffn_h2, s.anchor, n, j % g.HW, g.HW, gated, stream);
        gemm(gated, n, up, s.ffn_o);
        launch_add(xr, s.ffn_o, (long long)n * k_dim, stream);
      }
    }
  }

  void qkv(const Layer& lw, int pi, int b) const {
    const Parity& par = g.parity[std::size_t(pi)];
    const int r0 = g.starts[std::size_t(b)], rows = g.starts[std::size_t(b) + 1] - r0;
    bf16* slot = s.qkv_ring + std::size_t(g.slot_of(b)) * k_qkv_dim;
    launch_rms_norm(s.x + std::size_t(r0) * k_dim, lw.norm1, rows, s.h, stream);
    gemm(s.h, rows, lw.qkv, slot);
    launch_qk_rope(slot, RopeSpan{g.block_tokens(b), rows, b * k_block, g.HW, g.W, par.t_shift, par.xy_shift,
                                  s.rope[std::size_t(pi)]},
                   stream);
  }

  void attend(int pi, int b) const {
    const Parity& par = g.parity[std::size_t(pi)];
    const Step& sp = par.steps[std::size_t(b)];
    if (sp.pack_rows > 0) {
      launch_gather_rows(s.qkv_ring, s.src[std::size_t(pi)] + sp.pack_off, sp.pack_rows, k_qkv_dim, s.pack_qkv, stream);
      flash::attend({.q = s.pack_qkv, .k = s.pack_qkv + k_head_dim, .v = s.pack_qkv + 2 * k_head_dim,
                     .row_stride = k_qkv_dim, .head_stride = 3 * k_head_dim, .rows = sp.pack_rows,
                     .q_heads = k_heads, .kv_heads = k_heads, .head_dim = k_head_dim, .mask = flash::Mask::full,
                     .segments = s.segs[std::size_t(pi)] + sp.seg_off, .segment_count = sp.segs, .out = s.pack_out},
                    stream);
      launch_scatter_rows(s.pack_out, s.dst[std::size_t(pi)] + sp.pack_off, sp.pack_rows, k_dim, s.attn_ring, stream);
    }
    const int rows = g.starts[std::size_t(b) + 1] - g.starts[std::size_t(b)], tok = g.block_tokens(b);
    bf16* slot = s.qkv_ring + std::size_t(g.slot_of(b)) * k_qkv_dim;
    flash::attend({.q = slot + std::size_t(tok) * k_qkv_dim, .k = slot + k_head_dim, .v = slot + 2 * k_head_dim,
                   .row_stride = k_qkv_dim, .head_stride = 3 * k_head_dim, .rows = k_globals, .q_heads = k_heads,
                   .kv_heads = k_heads, .head_dim = k_head_dim, .kv_rows = rows, .mask = flash::Mask::full,
                   .out = s.attn_ring + (std::size_t(g.slot_of(b)) + tok) * k_dim},
                  stream);
  }

  void post(const Layer& lw, int c) const {
    const int c0 = g.starts[std::size_t(c)], rows = g.starts[std::size_t(c) + 1] - c0;
    bf16* xr = s.x + std::size_t(c0) * k_dim;
    gemm(s.attn_ring + std::size_t(g.slot_of(c)) * k_dim, rows, lw.out, s.h);
    launch_residual(xr, s.h, lw.scale1, rows, stream);
    for (int i = 0; i < rows; i += d.ffn_rows) {
      const int n = std::min(d.ffn_rows, rows - i);
      bf16* xi = xr + std::size_t(i) * k_dim;
      launch_rms_norm(xi, lw.norm2, n, s.h, stream);
      gemm(s.h, n, lw.w1, s.ffn_h1);
      launch_swiglu(s.ffn_h1, n, s.ffn_h2, stream);
      gemm(s.ffn_h2, n, lw.w2, s.ffn_o);
      launch_residual(xi, s.ffn_o, lw.scale2, n, stream);
    }
  }

  void layers() {
    for (int l = 0; l < cfg.layers; ++l) {
      CUDA_CHECK(cudaStreamWaitEvent(stream, ready[std::size_t(l)].ev, 0));
      if (cfg.use_anchor && l == cfg.tap_at) tap(0);
      const Layer lw = layer(l);
      const int pi = l % 2;
      for (int b = 0; b < g.blocks; ++b) {
        qkv(lw, pi, b);
        attend(pi, b);
        for (int c : g.parity[std::size_t(pi)].posts[std::size_t(b)]) post(lw, c);
      }
    }
  }

  void prime(bf16* state, const bf16* first, long long frame_elems) const {
    if (primed) return;
    const std::size_t bytes = std::size_t(frame_elems) * sizeof(bf16);
    CUDA_CHECK(cudaMemcpyAsync(state, first, bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(state + frame_elems, first, bytes, cudaMemcpyDeviceToDevice, stream));
  }

  void advance(bf16* state, const bf16* in, int frames, long long frame_elems) const {
    const std::size_t bytes = std::size_t(frame_elems) * sizeof(bf16);
    if (frames >= 2) {
      CUDA_CHECK(cudaMemcpyAsync(state, in + (frames - 2) * frame_elems, 2 * bytes, cudaMemcpyDeviceToDevice, stream));
      return;
    }
    CUDA_CHECK(cudaMemcpyAsync(state, state + frame_elems, bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(state + frame_elems, in, bytes, cudaMemcpyDeviceToDevice, stream));
  }

  void dense(const DenseBlock& blk, bf16* x, bf16* c, bf16* y, const Plane& p, bf16* state) const {
    const long long fe = p.channels * p.pixels();
    launch_conv3(x, blk.conv.w, blk.conv.b, p, p.channels, blk.dil, c, stream);
    prime(state, c, fe);
    launch_temporal_mix(c, state, blk.mix.w, blk.mix.b, p, y, stream);
    advance(state, c, p.frames, fe);
    const Layout l = nchw(p.frames, p.channels, int(p.pixels()));
    launch_group_stats(y, l, blk.groups, s.stats, stream);
    launch_group_silu_res(x, y, l, blk.groups, s.stats, blk.gn_w, blk.gn_b, stream);
  }

  void detail(const bf16* q, const bf16* rgb, int k) {
    const Plane pq{k, k_detail_ch, 4 * g.H, 4 * g.W}, ph{k, k_h_ch, 8 * g.H, 8 * g.W}, pf{k, k_f_ch, 16 * g.H, 16 * g.W};
    launch_rgb_inject(q, rgb, 4, st.rgb_q.w, st.rgb_q.b, pq, s.xq, stream);
    for (std::size_t i = 0; i < st.q_blocks.size(); ++i) dense(st.q_blocks[i], s.xq, s.cq, s.yq, pq, s.sq[i]);
    launch_shuffle_up(s.xq, st.up_h.w, st.up_h.b, pq, k_h_ch, s.xh, stream);
    launch_rgb_inject(s.xh, rgb, 2, st.rgb_h.w, st.rgb_h.b, ph, s.xh, stream);
    for (std::size_t i = 0; i < st.h_blocks.size(); ++i) dense(st.h_blocks[i], s.xh, s.ch, s.yh, ph, s.sh[i]);
    launch_shuffle_up(s.xh, st.up_f.w, st.up_f.b, ph, k_f_ch, s.xf, stream);
    launch_rgb_inject(s.xf, rgb, 1, st.rgb_f.w, st.rgb_f.b, pf, s.xf, stream);
    const long long fe = k_f_ch * pf.pixels();
    for (std::size_t i = 0; i < st.f_blocks.size(); ++i) {
      const DwBlock& f = st.f_blocks[i];
      launch_dwconv3(s.xf, f.dw.w, f.dw.b, pf, s.df, stream);
      prime(s.sf[i], s.df, fe);
      launch_dw_tail(s.xf, s.df, s.sf[i], f.tdw, f.pw1.w, f.pw1.b, f.pw2.w, f.pw2.b, pf, stream);
      advance(s.sf[i], s.df, k, fe);
    }
    launch_conv3(s.xf, st.out_conv.w, st.out_conv.b, pf, 3, 1, s.delta, stream);
    primed = true;
  }

  int block_rgb(int b, int keep) {
    const int n = g.block_frames(b), tok = n * g.HW, frames = block_output_frames(n);
    launch_layer_norm(s.x + std::size_t(g.starts[std::size_t(b)]) * k_dim, st.norm_out_w, st.norm_out_b, tok, s.u, stream);
    gemm(s.u, tok, st.proj_out, s.proj);
    launch_unpatch(s.proj, n, g.H, g.W, 3, 16, k_trim, s.base, stream);
    if (cfg.use_detail) {
      gemm(s.u, tok, st.detail_in, s.dq);
      launch_unpatch(s.dq, n, g.H, g.W, k_detail_ch, 4, k_trim, s.qd, stream);
    }
    const int count = std::min(keep, frames);
    for (int f = 0; f < count; f += d.piece) {
      const int k = std::min(d.piece, frames - f);
      const bf16* rgb = s.base + std::size_t(f) * 3 * d.px16;
      if (cfg.use_detail) detail(s.qd + std::size_t(f) * k_detail_ch * d.px4, rgb, k);
      launch_finalize(rgb, cfg.use_detail ? s.delta : nullptr, k, 16 * g.H, 16 * g.W,
                      s.out_u8 + std::size_t(f) * d.px16 * 3, s.out_f32 ? s.out_f32 + std::size_t(f) * d.px16 * 3 : nullptr,
                      stream);
    }
    return count;
  }
};

}

Decoder::Decoder(const Safetensors& file) : impl_(std::make_unique<Impl>()) {
  Impl& m = *impl_;
  m.cfg = read_config(file.metadata(), file.names());
  {
    Bump b = Bump::measure();
    carve_statics(b, m.cfg);
    m.static_bytes = b.bytes();
  }
  {
    Bump b = Bump::measure();
    carve_layer(b);
    m.layer_bytes = b.bytes();
  }
  m.layers_off = round_up(m.static_bytes, std::size_t(256));
  m.weights = pin(m.weights_bytes(), "crispvae weights");
  const Loader ld{file};
  Bump sb = Bump::over(m.weights->data(), m.static_bytes);
  load_statics(ld, carve_statics(sb, m.cfg), m.cfg);
  for (int l = 0; l < m.cfg.layers; ++l) {
    Bump lb = Bump::over(m.weights->data() + m.layers_off + std::size_t(l) * m.layer_bytes, m.layer_bytes);
    load_layer(ld, carve_layer(lb), l);
  }
}

Decoder::~Decoder() = default;

const Config& Decoder::config() const { return impl_->cfg; }

void Decoder::set_vram_budget(std::size_t bytes) { impl_->vram_budget = bytes; }

std::size_t Decoder::scratch_bytes(int t, int h, int w, bool with_f32) const {
  if (t <= 0) throw std::invalid_argument("crispvae: latent_t must be positive");
  return impl_->arena_bytes(impl_->geometry(t == 1 ? k_block : t, h, w), with_f32);
}

std::vector<std::uint8_t> Decoder::decode(const float* latent, int t, int h, int w, void* scratch,
                                          std::size_t scratch_bytes, cudaStream_t stream,
                                          std::vector<float>* frames_f32) const {
  if (latent == nullptr) throw std::invalid_argument("crispvae: null latent");
  const bool still = t == 1;
  check_dims(still ? k_block : t, h, w);
  const Geometry& g = impl_->geometry(still ? k_block : t, h, w);
  const std::size_t need = impl_->arena_bytes(g, frames_f32 != nullptr);
  if (scratch_bytes < need)
    throw std::runtime_error("crispvae: scratch arena holds " + std::to_string(scratch_bytes) + " bytes, decode needs " +
                             std::to_string(need));
  const int total = output_frames(t);
  const std::size_t frame_bytes = checked_mul(std::size_t(256) * std::size_t(g.HW), 3, "output frame bytes");
  const std::size_t out_bytes = checked_mul(std::size_t(total), frame_bytes, "output bytes");
  if (frames_f32) checked_mul(out_bytes, sizeof(float), "f32 output bytes");

  std::vector<float> repeated;
  const float* z = latent;
  if (still) {
    const std::size_t plane = std::size_t(h) * std::size_t(w);
    repeated.resize(checked_mul(std::size_t(k_latent) * k_block, plane, "still latent repeat"));
    for (int c = 0; c < k_latent; ++c)
      for (int k = 0; k < k_block; ++k)
        std::memcpy(repeated.data() + (std::size_t(c) * k_block + k) * plane, latent + std::size_t(c) * plane,
                    plane * sizeof(float));
    z = repeated.data();
  }
  Bump b = Bump::over(scratch, scratch_bytes);
  const Scratch s = carve_scratch(b, impl_->sizes(), g, frames_f32 != nullptr);

  std::vector<std::uint8_t> out(out_bytes);
  if (frames_f32) frames_f32->assign(out.size(), 0.f);
  DrainGuard guard{stream};
  Stager stager(impl_->ensure_io(std::size_t(k_block_frames_max) * frame_bytes), std::size_t(k_block_frames_max) * frame_bytes);

  Run run(*impl_, g, s, stream);
  run.upload(z);
  run.embed();
  if (impl_->cfg.use_anchor) run.anchor();
  run.layers();
  if (impl_->cfg.use_anchor) run.tap(1);
  int f0 = 0;
  for (int blk = 0; blk < g.blocks && f0 < total; ++blk) {
    const int n = run.block_rgb(blk, total - f0);
    stager.push(out.data() + std::size_t(f0) * frame_bytes, s.out_u8, std::size_t(n) * frame_bytes, stream);
    if (frames_f32)
      CUDA_CHECK(cudaMemcpyAsync(frames_f32->data() + std::size_t(f0) * frame_bytes, s.out_f32,
                                 std::size_t(n) * frame_bytes * sizeof(float), cudaMemcpyDeviceToHost, stream));
    f0 += n;
  }
  stager.flush_all();
  gpu::sync_download(stream);
  guard.synced = true;
  if (f0 != total) throw std::runtime_error("crispvae: decoded " + std::to_string(f0) + " of " + std::to_string(total) + " frames");
  return out;
}

}
