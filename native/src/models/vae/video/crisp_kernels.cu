#include "models/vae/video/crisp_kernels.h"

#include "core/check.h"
#include "models/vae/video/config.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace h3::vae::crisp {
namespace {

constexpr double k_lat_mean[k_latent] = {
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264};
constexpr double k_lat_std[k_latent] = {
    1.2223774194717407, 1.2767263650894165, 1.68317747116088865, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.96531379222869875, 1.05698859691619875,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049925, 0.7197399735450745, 0.69362932443618775,
    2.961095094680786, 2.7694199085235595, 3.0496184825897215, 2.1088054180145265,
    3.276226282119751, 3.1627357006073, 2.28168129920959475, 2.6127843856811525};

struct LatentStats {
  float mean[k_latent], stdv[k_latent];
};
struct PixelStats {
  float mean[3], stdv[3];
};

constexpr int k_threads = 256;
constexpr long long k_grid_cap = 65535LL * 16;

int grid_for(long long n, int block = k_threads) {
  return int(std::min<long long>((n + block - 1) / block, k_grid_cap));
}

void launched() { CUDA_CHECK(cudaGetLastError()); }

__device__ __forceinline__ float rb(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }
__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

template <int Threads>
__device__ __forceinline__ float block_sum(float v, float* buf) {
  constexpr int warps = Threads / 32;
  v = warp_sum(v);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __syncthreads();
  if (lane == 0) buf[warp] = v;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < warps; ++w) total += buf[w];
  return total;
}

__global__ void embed_prep_kernel(const float* __restrict__ z, int n, const bf16* __restrict__ pw,
                                  const bf16* __restrict__ pb, LatentStats ls, bf16* __restrict__ out) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    float zc[k_latent];
#pragma unroll
    for (int c = 0; c < k_latent; ++c) {
      const float v = rb(z[(long long)c * n + i]);
      zc[c] = rb(rb(v * rb(ls.stdv[c])) + rb(ls.mean[c]));
    }
    for (int o = 0; o < k_latent; ++o) {
      float acc = 0.f;
#pragma unroll
      for (int c = 0; c < k_latent; ++c) acc += ld(pw + o * k_latent + c) * zc[c];
      out[i * k_latent + o] = __float2bfloat16_rn(acc + ld(pb + o));
    }
  }
}

__device__ __forceinline__ void load8(const bf16* p, float (&v)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void store8(bf16* p, const float (&v)[8]) {
  uint4 raw;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  *reinterpret_cast<uint4*>(p) = raw;
}

static_assert(k_dim == k_threads * 8, "row kernels give each thread 8 contiguous channels");

__global__ void rms_norm_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ out) {
  __shared__ float buf[k_threads / 32];
  const long long row = blockIdx.x;
  const int c0 = threadIdx.x * 8;
  float v[8], g[8];
  load8(x + row * k_dim + c0, v);
  load8(w + c0, g);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
  const float inv = rsqrtf(block_sum<k_threads>(ss, buf) / float(k_dim) + k_eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = rb(v[i] * inv) * g[i];
  store8(out + row * k_dim + c0, v);
}

__global__ void layer_norm_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w, const bf16* __restrict__ b,
                                  bf16* __restrict__ out) {
  __shared__ float buf[k_threads / 32];
  const long long row = blockIdx.x;
  const int c0 = threadIdx.x * 8;
  float v[8], g[8], bb[8];
  load8(x + row * k_dim + c0, v);
  load8(w + c0, g);
  load8(b + c0, bb);
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += v[i];
  const float mean = block_sum<k_threads>(s, buf) / float(k_dim);
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sq += (v[i] - mean) * (v[i] - mean);
  const float rstd = rsqrtf(block_sum<k_threads>(sq, buf) / float(k_dim) + k_eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = (v[i] - mean) * rstd * g[i] + bb[i];
  store8(out + row * k_dim + c0, v);
}

constexpr int k_rope_pairs = 24;

__global__ void qk_rope_kernel(bf16* __restrict__ qkv, RopeSpan s) {
  __shared__ float nbuf[8][k_head_dim];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x, unit = blockIdx.y * 8 + warp;
  if (unit >= 2 * k_heads) return;
  bf16* p = qkv + (long long)row * k_qkv_dim + (unit >> 1) * 3 * k_head_dim + (unit & 1) * k_head_dim;
  const float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(p)[lane]);
  const float inv = rsqrtf(warp_sum(f.x * f.x + f.y * f.y) / float(k_head_dim) + k_eps);
  float n[2] = {rb(f.x * inv), rb(f.y * inv)};
  if (row >= s.tokens) {
    reinterpret_cast<__nv_bfloat162*>(p)[lane] = __floats2bfloat162_rn(n[0], n[1]);
    return;
  }
  nbuf[warp][2 * lane] = n[0];
  nbuf[warp][2 * lane + 1] = n[1];
  __syncwarp();
  const int t = s.t0 + row / s.HW, yx = row % s.HW, y = yx / s.W, x = yx % s.W;
  const int res[3] = {(t + s.t_shift) % 5, (y + s.xy_shift) % 16, (x + s.xy_shift) % 16};
  float out[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int d = 2 * lane + e;
    if (d >= 2 * k_rope_pairs) {
      out[e] = n[e];
      continue;
    }
    const int j = d < k_rope_pairs ? d : d - k_rope_pairs, axis = j / 8, fr = j % 8;
    const float* cs = s.table + ((axis * 16 + res[axis]) * 8 + fr) * 2;
    const float c = rb(cs[0]), sn = rb(cs[1]);
    const float x1 = nbuf[warp][j], x2 = nbuf[warp][j + k_rope_pairs];
    out[e] = d < k_rope_pairs ? rb(rb(x1 * c) - rb(x2 * sn)) : rb(rb(x1 * sn) + rb(x2 * c));
  }
  reinterpret_cast<__nv_bfloat162*>(p)[lane] = __floats2bfloat162_rn(out[0], out[1]);
}

__global__ void copy_rows_kernel(const bf16* __restrict__ src, const std::int32_t* __restrict__ idx, int cols,
                                 bf16* __restrict__ dst, bool scatter) {
  const int r = blockIdx.x, at = idx[r];
  if (at < 0) return;
  const long long s_row = scatter ? r : at, d_row = scatter ? at : r;
  const uint4* s = reinterpret_cast<const uint4*>(src + s_row * cols);
  uint4* d = reinterpret_cast<uint4*>(dst + d_row * cols);
  for (int i = threadIdx.x; i < cols / 8; i += blockDim.x) d[i] = s[i];
}

__global__ void residual_kernel(bf16* __restrict__ x, const bf16* __restrict__ y, const bf16* __restrict__ scale,
                                long long count) {
  for (long long i = (blockIdx.x * (long long)blockDim.x + threadIdx.x) * 8; i < count;
       i += (long long)gridDim.x * blockDim.x * 8) {
    float xv[8], yv[8], sv[8];
    load8(x + i, xv);
    load8(y + i, yv);
    load8(scale + (i % k_dim), sv);
#pragma unroll
    for (int k = 0; k < 8; ++k) xv[k] = xv[k] + rb(sv[k] * yv[k]);
    store8(x + i, xv);
  }
}

__global__ void add_kernel(bf16* __restrict__ x, const bf16* __restrict__ y, long long count) {
  for (long long i = (blockIdx.x * (long long)blockDim.x + threadIdx.x) * 8; i < count;
       i += (long long)gridDim.x * blockDim.x * 8) {
    float xv[8], yv[8];
    load8(x + i, xv);
    load8(y + i, yv);
#pragma unroll
    for (int k = 0; k < 8; ++k) xv[k] += yv[k];
    store8(x + i, xv);
  }
}

__global__ void swiglu_kernel(const bf16* __restrict__ h, long long count, bf16* __restrict__ out) {
  for (long long i = (blockIdx.x * (long long)blockDim.x + threadIdx.x) * 8; i < count;
       i += (long long)gridDim.x * blockDim.x * 8) {
    const long long row = i / k_ff_half, col = i % k_ff_half;
    float a[8], b[8];
    load8(h + row * 2 * k_ff_half + col, a);
    load8(h + row * 2 * k_ff_half + k_ff_half + col, b);
#pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = rb(silu(a[k])) * b[k];
    store8(out + i, a);
  }
}

__global__ void anchor_logits_kernel(const bf16* __restrict__ kk, const bf16* __restrict__ query, int n,
                                     float* __restrict__ logits) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const long long unit = blockIdx.x * 8LL + warp;
  if (unit >= (long long)n * k_anchor_heads) return;
  const long long i = unit / k_anchor_heads;
  const int h = int(unit % k_anchor_heads);
  const float2 k = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(kk + i * k_anchor_heads * k_anchor_key + h * k_anchor_key)[lane]);
  const float2 q = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(query + h * k_anchor_key)[lane]);
  const float s = warp_sum(rb(k.x * q.x) + rb(k.y * q.y));
  if (lane == 0) logits[unit] = rb(s) / 8.f;
}

__global__ void anchor_softmax_kernel(float* __restrict__ logits, int T, int HW) {
  const int unit = blockIdx.x * blockDim.x + threadIdx.x;
  if (unit >= HW * k_anchor_heads) return;
  const long long step = (long long)HW * k_anchor_heads;
  float top = -3.4e38f;
  for (int t = 0; t < T; ++t) top = fmaxf(top, logits[t * step + unit]);
  float sum = 0.f;
  for (int t = 0; t < T; ++t) sum += expf(logits[t * step + unit] - top);
  for (int t = 0; t < T; ++t) logits[t * step + unit] = expf(logits[t * step + unit] - top) / sum;
}

__global__ void anchor_stats_kernel(const bf16* __restrict__ x, const float* __restrict__ wts, int T, int HW,
                                    int slot_rows, bf16* __restrict__ feat) {
  const int hw = blockIdx.x, c0 = threadIdx.x * 8, head = c0 / (k_dim / k_anchor_heads);
  float s1[8] = {}, s2[8] = {}, p[8] = {};
  for (int t = 0; t < T; ++t) {
    const long long row = (long long)(t / 5) * slot_rows + (t % 5) * HW + hw;
    float e[8];
    load8(x + row * k_dim + c0, e);
    const float w = wts[((long long)t * HW + hw) * k_anchor_heads + head];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      s1[k] += e[k];
      s2[k] += e[k] * e[k];
      p[k] += w * e[k];
    }
  }
  float mean[8], rms[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    mean[k] = s1[k] / float(T);
    rms[k] = sqrtf(fmaxf(s2[k] / float(T) - mean[k] * mean[k], 0.f) + 1e-6f);
  }
  bf16* out = feat + (long long)hw * k_anchor_feat;
  store8(out + c0, mean);
  store8(out + k_dim + c0, rms);
  store8(out + 2 * k_dim + c0, p);
}

__global__ void im2col3_kernel(const bf16* __restrict__ a, int H, int W, int C, bf16* __restrict__ col) {
  const long long total = (long long)H * W * C * 9;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
    const int k = int(i % 9), ci = int((i / 9) % C);
    const long long hw = i / (9LL * C);
    const int y = int(hw / W) + k / 3 - 1, x = int(hw % W) + k % 3 - 1;
    col[i] = (y >= 0 && y < H && x >= 0 && x < W) ? a[((long long)y * W + x) * C + ci] : __float2bfloat16_rn(0.f);
  }
}

__device__ __forceinline__ long long at(const Layout& l, int f, int c, long long p) {
  return f * l.frame_stride + (long long)c * l.c_stride + p * l.p_stride;
}

constexpr int k_gn_threads = 512;

__global__ void group_stats_kernel(const bf16* __restrict__ y, Layout l, int groups, float2* __restrict__ stats) {
  __shared__ float buf[k_gn_threads / 32];
  const int f = blockIdx.x / groups, g = blockIdx.x % groups, cpg = l.channels / groups;
  const long long n = (long long)cpg * l.pixels;
  float s = 0.f;
  for (long long e = threadIdx.x; e < n; e += k_gn_threads)
    s += ld(y + at(l, f, g * cpg + int(e / l.pixels), e % l.pixels));
  const float mean = block_sum<k_gn_threads>(s, buf) / float(n);
  float sq = 0.f;
  for (long long e = threadIdx.x; e < n; e += k_gn_threads) {
    const float d = ld(y + at(l, f, g * cpg + int(e / l.pixels), e % l.pixels)) - mean;
    sq += d * d;
  }
  const float var = block_sum<k_gn_threads>(sq, buf) / float(n);
  if (threadIdx.x == 0) stats[blockIdx.x] = make_float2(mean, rsqrtf(var + k_eps));
}

__global__ void group_silu_res_kernel(bf16* __restrict__ x, const bf16* __restrict__ y, Layout l, int groups,
                                      const float2* __restrict__ stats, const bf16* __restrict__ gamma,
                                      const bf16* __restrict__ beta) {
  const long long total = (long long)l.frames * l.channels * l.pixels;
  const int cpg = l.channels / groups;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
    const long long p = i % l.pixels;
    const int c = int((i / l.pixels) % l.channels), f = int(i / ((long long)l.pixels * l.channels));
    const float2 st = stats[f * groups + c / cpg];
    const float a = st.y * ld(gamma + c), b = -a * st.x + ld(beta + c);
    const long long o = at(l, f, c, p);
    x[o] = __float2bfloat16_rn(ld(x + o) + rb(silu(rb(ld(y + o) * a + b))));
  }
}

__global__ void tap_concat_kernel(const bf16* __restrict__ x, const bf16* __restrict__ anchor, int hw0, int HW,
                                  bf16* __restrict__ out) {
  const long long r = blockIdx.x;
  const int hw = int((hw0 + r) % HW);
  const uint4* xs = reinterpret_cast<const uint4*>(x + r * k_dim);
  const uint4* as = reinterpret_cast<const uint4*>(anchor + (long long)hw * k_anchor_ch);
  uint4* d = reinterpret_cast<uint4*>(out + r * (k_dim + k_anchor_ch));
  for (int i = threadIdx.x; i < (k_dim + k_anchor_ch) / 8; i += blockDim.x) d[i] = i < k_dim / 8 ? xs[i] : as[i - k_dim / 8];
}

__global__ void tap_gate_kernel(const bf16* __restrict__ gate, const bf16* __restrict__ anchor, long long count,
                                int hw0, int HW, bf16* __restrict__ out) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < count; i += (long long)gridDim.x * blockDim.x) {
    const long long r = i / k_anchor_ch;
    const int c = int(i % k_anchor_ch), hw = int((hw0 + r) % HW);
    out[i] = __float2bfloat16_rn(rb(sigmoid(ld(gate + i))) * ld(anchor + (long long)hw * k_anchor_ch + c));
  }
}

__global__ void unpatch_kernel(const bf16* __restrict__ proj, int H, int W, int C, int p, int trim, long long total,
                               bf16* __restrict__ out) {
  const int Hp = H * p, Wp = W * p, width = C * 4 * p * p;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
    const int X = int(i % Wp), Y = int((i / Wp) % Hp), c = int((i / ((long long)Wp * Hp)) % C);
    const int ff = int(i / ((long long)Wp * Hp * C)) + trim, t = ff / 4, ft = ff % 4;
    const long long tok = ((long long)t * H + Y / p) * W + X / p;
    out[i] = proj[tok * width + ((c * 4 + ft) * p + Y % p) * p + X % p];
  }
}

__global__ void rgb_inject_kernel(const bf16* src, const bf16* __restrict__ rgb, int pool, const bf16* __restrict__ w,
                                  const bf16* __restrict__ b, Plane pl, bf16* out) {
  const long long px = pl.pixels(), total = pl.frames * px;
  const int Wr = pl.w * pool;
  const long long rgb_plane = px * pool * pool;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
    const int f = int(i / px);
    const long long pix = i % px;
    const int y = int(pix / pl.w), x = int(pix % pl.w);
    float pr[3];
#pragma unroll
    for (int ci = 0; ci < 3; ++ci) {
      const bf16* plane = rgb + ((long long)f * 3 + ci) * rgb_plane;
      float s = 0.f;
      for (int dy = 0; dy < pool; ++dy)
        for (int dx = 0; dx < pool; ++dx) s += ld(plane + (long long)(y * pool + dy) * Wr + x * pool + dx);
      pr[ci] = pool == 1 ? s : rb(s / float(pool * pool));
    }
    for (int co = 0; co < pl.channels; ++co) {
      const float v = ld(b + co) + ld(w + co * 3) * pr[0] + ld(w + co * 3 + 1) * pr[1] + ld(w + co * 3 + 2) * pr[2];
      const long long o = ((long long)f * pl.channels + co) * px + pix;
      out[o] = __float2bfloat16_rn(ld(src + o) + rb(v));
    }
  }
}

constexpr int k_px_tile = 128;

template <int Cot>
__global__ void conv3_kernel(const bf16* __restrict__ in, const bf16* __restrict__ w, const bf16* __restrict__ b,
                             Plane pl, int c_out, int dil, bf16* __restrict__ out) {
  extern __shared__ float ws[];
  const int ci_n = pl.channels, co0 = blockIdx.y * Cot, f = blockIdx.z;
  for (int i = threadIdx.x; i < Cot * ci_n * 9; i += blockDim.x) {
    const int j = i / (ci_n * 9);
    ws[i] = co0 + j < c_out ? ld(w + (long long)(co0 + j) * ci_n * 9 + i % (ci_n * 9)) : 0.f;
  }
  __syncthreads();
  const long long px = pl.pixels(), pix = (long long)blockIdx.x * k_px_tile + threadIdx.x;
  if (pix >= px) return;
  const int y = int(pix / pl.w), x = int(pix % pl.w);
  float acc[Cot] = {};
  for (int ci = 0; ci < ci_n; ++ci) {
    const bf16* plane = in + ((long long)f * ci_n + ci) * px;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      const int yy = y + (k / 3 - 1) * dil, xx = x + (k % 3 - 1) * dil;
      if (yy < 0 || yy >= pl.h || xx < 0 || xx >= pl.w) continue;
      const float v = ld(plane + (long long)yy * pl.w + xx);
#pragma unroll
      for (int j = 0; j < Cot; ++j) acc[j] += ws[(j * ci_n + ci) * 9 + k] * v;
    }
  }
#pragma unroll
  for (int j = 0; j < Cot; ++j)
    if (co0 + j < c_out) out[((long long)f * c_out + co0 + j) * px + pix] = __float2bfloat16_rn(acc[j] + ld(b + co0 + j));
}

__global__ void dwconv3_kernel(const bf16* __restrict__ in, const bf16* __restrict__ w, const bf16* __restrict__ b,
                               Plane pl, bf16* __restrict__ out) {
  const long long px = pl.pixels(), total = pl.elems();
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
    const long long pix = i % px, plane = i / px;
    const int c = int(plane % pl.channels), y = int(pix / pl.w), x = int(pix % pl.w);
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      const int yy = y + k / 3 - 1, xx = x + k % 3 - 1;
      if (yy >= 0 && yy < pl.h && xx >= 0 && xx < pl.w) acc += ld(w + c * 9 + k) * ld(in + plane * px + (long long)yy * pl.w + xx);
    }
    out[i] = __float2bfloat16_rn(acc + ld(b + c));
  }
}

__device__ __forceinline__ const bf16* tap_frame(const bf16* x, const bf16* state, int idx, long long frame_elems) {
  return idx < 2 ? state + idx * frame_elems : x + (idx - 2) * frame_elems;
}

template <int Cot>
__global__ void temporal_mix_kernel(const bf16* __restrict__ x, const bf16* __restrict__ state,
                                    const bf16* __restrict__ w, const bf16* __restrict__ b, Plane pl,
                                    bf16* __restrict__ out) {
  extern __shared__ float ws[];
  const int C = pl.channels, co0 = blockIdx.y * Cot, f = blockIdx.z;
  for (int i = threadIdx.x; i < Cot * 3 * C; i += blockDim.x) {
    const int j = i / (3 * C);
    ws[i] = co0 + j < C ? ld(w + (long long)(co0 + j) * 3 * C + i % (3 * C)) : 0.f;
  }
  __syncthreads();
  const long long px = pl.pixels(), pix = (long long)blockIdx.x * k_px_tile + threadIdx.x;
  if (pix >= px) return;
  const long long frame_elems = (long long)C * px;
  float acc[Cot] = {};
  for (int tap = 0; tap < 3; ++tap) {
    const bf16* src = tap_frame(x, state, f + tap, frame_elems);
    for (int ci = 0; ci < C; ++ci) {
      const float v = ld(src + (long long)ci * px + pix);
#pragma unroll
      for (int j = 0; j < Cot; ++j) acc[j] += ws[j * 3 * C + tap * C + ci] * v;
    }
  }
#pragma unroll
  for (int j = 0; j < Cot; ++j)
    if (co0 + j < C) out[((long long)f * C + co0 + j) * px + pix] = __float2bfloat16_rn(acc[j] + ld(b + co0 + j));
}

template <int Cot>
__global__ void shuffle_up_kernel(const bf16* __restrict__ in, const bf16* __restrict__ w, const bf16* __restrict__ b,
                                  Plane pl, int c_out, bf16* __restrict__ out) {
  extern __shared__ float ws[];
  const int ci_n = pl.channels, sc_n = 4 * c_out, sc0 = blockIdx.y * Cot, f = blockIdx.z;
  for (int i = threadIdx.x; i < Cot * ci_n; i += blockDim.x) {
    const int j = i / ci_n;
    ws[i] = sc0 + j < sc_n ? ld(w + (long long)(sc0 + j) * ci_n + i % ci_n) : 0.f;
  }
  __syncthreads();
  const long long px = pl.pixels(), pix = (long long)blockIdx.x * k_px_tile + threadIdx.x;
  if (pix >= px) return;
  float acc[Cot] = {};
  for (int ci = 0; ci < ci_n; ++ci) {
    const float v = ld(in + ((long long)f * ci_n + ci) * px + pix);
#pragma unroll
    for (int j = 0; j < Cot; ++j) acc[j] += ws[j * ci_n + ci] * v;
  }
  const int y = int(pix / pl.w), x = int(pix % pl.w), W2 = 2 * pl.w;
  const long long out_px = 4 * px;
#pragma unroll
  for (int j = 0; j < Cot; ++j) {
    const int sc = sc0 + j;
    if (sc >= sc_n) continue;
    const int co = sc / 4, yy = 2 * y + (sc % 4) / 2, xx = 2 * x + sc % 2;
    out[((long long)f * c_out + co) * out_px + (long long)yy * W2 + xx] = __float2bfloat16_rn(acc[j] + ld(b + sc));
  }
}

constexpr int k_dw_c = 16, k_dw_e = 32;

__global__ void dw_tail_kernel(bf16* __restrict__ x, const bf16* __restrict__ y, const bf16* __restrict__ state,
                               const bf16* __restrict__ tdw, const bf16* __restrict__ pw1, const bf16* __restrict__ pw1_b,
                               const bf16* __restrict__ pw2, const bf16* __restrict__ pw2_b, Plane pl) {
  __shared__ float s_t[3 * k_dw_c], s_w1[k_dw_e * k_dw_c], s_b1[k_dw_e], s_w2[k_dw_c * k_dw_e], s_b2[k_dw_c];
  for (int i = threadIdx.x; i < k_dw_e * k_dw_c; i += blockDim.x) {
    s_w1[i] = ld(pw1 + i);
    s_w2[i] = ld(pw2 + i);
  }
  for (int i = threadIdx.x; i < 3 * k_dw_c; i += blockDim.x) s_t[i] = ld(tdw + i);
  for (int i = threadIdx.x; i < k_dw_e; i += blockDim.x) s_b1[i] = ld(pw1_b + i);
  for (int i = threadIdx.x; i < k_dw_c; i += blockDim.x) s_b2[i] = ld(pw2_b + i);
  __syncthreads();
  const long long px = pl.pixels(), total = pl.frames * px, frame_elems = (long long)k_dw_c * px;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
    const int f = int(i / px);
    const long long pix = i % px;
    const bf16* y2 = tap_frame(y, state, f + 2, frame_elems);
    const bf16* y1 = tap_frame(y, state, f + 1, frame_elems);
    const bf16* y0 = tap_frame(y, state, f, frame_elems);
    float v[k_dw_c];
#pragma unroll
    for (int c = 0; c < k_dw_c; ++c) {
      const long long o = (long long)c * px + pix;
      float a = rb(ld(y2 + o) * rb(s_t[2 * k_dw_c + c]));
      a = rb(a + ld(y1 + o) * rb(s_t[k_dw_c + c]));
      v[c] = rb(a + ld(y0 + o) * rb(s_t[c]));
    }
    float h[k_dw_e];
#pragma unroll
    for (int e = 0; e < k_dw_e; ++e) {
      float acc = s_b1[e];
#pragma unroll
      for (int c = 0; c < k_dw_c; ++c) acc += s_w1[e * k_dw_c + c] * v[c];
      h[e] = rb(silu(rb(acc)));
    }
#pragma unroll
    for (int c = 0; c < k_dw_c; ++c) {
      float acc = s_b2[c];
#pragma unroll
      for (int e = 0; e < k_dw_e; ++e) acc += s_w2[c * k_dw_e + e] * h[e];
      const long long o = (long long)f * frame_elems + (long long)c * px + pix;
      x[o] = __float2bfloat16_rn(ld(x + o) + rb(acc));
    }
  }
}

__global__ void finalize_kernel(const bf16* __restrict__ base, const bf16* __restrict__ delta, int frames, long long px,
                                PixelStats ps, std::uint8_t* __restrict__ out_u8, float* __restrict__ out_f32) {
  const long long total = frames * px;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
    const long long f = i / px, pix = i % px;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const long long o = (f * 3 + c) * px + pix;
      float v = ld(base + o);
      if (delta) v = rb(v + ld(delta + o));
      v = rb(rb(v * rb(ps.stdv[c])) + rb(ps.mean[c]));
      v = fminf(fmaxf(v, 0.f), 1.f);
      out_u8[i * 3 + c] = std::uint8_t(min(max(__float2int_rn(v * 255.f), 0), 255));
      if (out_f32) out_f32[i * 3 + c] = v;
    }
  }
}

template <class Kernel>
void launch_tiled(Kernel kernel, int cot, int weights_per_out, const Plane& pl, int outs, cudaStream_t stream,
                  auto... args) {
  const dim3 grid(unsigned((pl.pixels() + k_px_tile - 1) / k_px_tile), unsigned((outs + cot - 1) / cot),
                  unsigned(pl.frames));
  const std::size_t smem = std::size_t(cot) * weights_per_out * sizeof(float);
  if (smem > 48 * 1024) throw std::invalid_argument("crispvae: conv weight tile exceeds 48 KB shared memory");
  kernel<<<grid, k_px_tile, smem, stream>>>(args...);
  launched();
}

}

Layout nchw(int frames, int channels, int pixels) {
  return {frames, channels, pixels, (long long)channels * pixels, pixels, 1};
}

Layout nhwc(int channels, int pixels) { return {1, channels, pixels, (long long)channels * pixels, 1, channels}; }

void launch_embed_prep(const float* z, int T, int HW, const bf16* post_w, const bf16* post_b, bf16* out,
                       cudaStream_t stream) {
  LatentStats ls{};
  for (int c = 0; c < k_latent; ++c) ls.mean[c] = float(k_lat_mean[c]), ls.stdv[c] = float(k_lat_std[c]);
  const long long tokens = (long long)T * HW;
  if (T <= 0 || HW <= 0 || tokens > 0x7fffffffLL)
    throw std::invalid_argument("crispvae: embed of " + std::to_string(T) + "x" + std::to_string(HW) +
                                " tokens exceeds the int32 index range");
  const int n = int(tokens);
  embed_prep_kernel<<<grid_for(n), k_threads, 0, stream>>>(z, n, post_w, post_b, ls, out);
  launched();
}

void launch_rms_norm(const bf16* x, const bf16* w, int rows, bf16* out, cudaStream_t stream) {
  if (rows <= 0) return;
  rms_norm_kernel<<<rows, k_threads, 0, stream>>>(x, w, out);
  launched();
}

void launch_layer_norm(const bf16* x, const bf16* w, const bf16* b, int rows, bf16* out, cudaStream_t stream) {
  if (rows <= 0) return;
  layer_norm_kernel<<<rows, k_threads, 0, stream>>>(x, w, b, out);
  launched();
}

void launch_qk_rope(bf16* qkv, const RopeSpan& span, cudaStream_t stream) {
  if (span.rows <= 0) return;
  qk_rope_kernel<<<dim3(unsigned(span.rows), 2 * k_heads / 8), k_threads, 0, stream>>>(qkv, span);
  launched();
}

void launch_gather_rows(const bf16* src, const std::int32_t* idx, int n, int cols, bf16* dst, cudaStream_t stream) {
  if (n <= 0) return;
  copy_rows_kernel<<<n, k_threads, 0, stream>>>(src, idx, cols, dst, false);
  launched();
}

void launch_scatter_rows(const bf16* src, const std::int32_t* idx, int n, int cols, bf16* dst, cudaStream_t stream) {
  if (n <= 0) return;
  copy_rows_kernel<<<n, k_threads, 0, stream>>>(src, idx, cols, dst, true);
  launched();
}

void launch_residual(bf16* x, const bf16* y, const bf16* scale, int rows, cudaStream_t stream) {
  const long long count = (long long)rows * k_dim;
  if (count <= 0) return;
  residual_kernel<<<grid_for(count / 8), k_threads, 0, stream>>>(x, y, scale, count);
  launched();
}

void launch_add(bf16* x, const bf16* y, long long count, cudaStream_t stream) {
  if (count <= 0) return;
  if (count % 8 != 0) throw std::invalid_argument("crispvae: add count must be a multiple of 8");
  add_kernel<<<grid_for(count / 8), k_threads, 0, stream>>>(x, y, count);
  launched();
}

void launch_swiglu(const bf16* h, int rows, bf16* out, cudaStream_t stream) {
  const long long count = (long long)rows * k_ff_half;
  if (count <= 0) return;
  swiglu_kernel<<<grid_for(count / 8), k_threads, 0, stream>>>(h, count, out);
  launched();
}

void launch_anchor_logits(const bf16* kk, const bf16* query, int n, float* logits, cudaStream_t stream) {
  const long long units = (long long)n * k_anchor_heads;
  anchor_logits_kernel<<<unsigned((units + 7) / 8), k_threads, 0, stream>>>(kk, query, n, logits);
  launched();
}

void launch_anchor_softmax(float* logits, int T, int HW, cudaStream_t stream) {
  anchor_softmax_kernel<<<grid_for((long long)HW * k_anchor_heads), k_threads, 0, stream>>>(logits, T, HW);
  launched();
}

void launch_anchor_stats(const bf16* x, const float* weights, int T, int HW, int slot_rows, bf16* feat,
                         cudaStream_t stream) {
  anchor_stats_kernel<<<HW, k_threads, 0, stream>>>(x, weights, T, HW, slot_rows, feat);
  launched();
}

void launch_im2col3(const bf16* a, int H, int W, int C, bf16* col, cudaStream_t stream) {
  im2col3_kernel<<<grid_for((long long)H * W * C * 9), k_threads, 0, stream>>>(a, H, W, C, col);
  launched();
}

void launch_group_stats(const bf16* y, const Layout& l, int groups, float2* stats, cudaStream_t stream) {
  if (groups <= 0 || l.channels % groups != 0) throw std::invalid_argument("crispvae: channels not divisible by groups");
  group_stats_kernel<<<l.frames * groups, k_gn_threads, 0, stream>>>(y, l, groups, stats);
  launched();
}

void launch_group_silu_res(bf16* x, const bf16* y, const Layout& l, int groups, const float2* stats,
                           const bf16* gamma, const bf16* beta, cudaStream_t stream) {
  const long long total = (long long)l.frames * l.channels * l.pixels;
  group_silu_res_kernel<<<grid_for(total), k_threads, 0, stream>>>(x, y, l, groups, stats, gamma, beta);
  launched();
}

void launch_tap_concat(const bf16* x, const bf16* anchor, int rows, int hw0, int HW, bf16* out, cudaStream_t stream) {
  if (rows <= 0) return;
  tap_concat_kernel<<<rows, k_threads, 0, stream>>>(x, anchor, hw0, HW, out);
  launched();
}

void launch_tap_gate(const bf16* gate, const bf16* anchor, int rows, int hw0, int HW, bf16* out, cudaStream_t stream) {
  const long long count = (long long)rows * k_anchor_ch;
  if (count <= 0) return;
  tap_gate_kernel<<<grid_for(count), k_threads, 0, stream>>>(gate, anchor, count, hw0, HW, out);
  launched();
}

void launch_unpatch(const bf16* proj, int n, int H, int W, int C, int p, int trim, bf16* out, cudaStream_t stream) {
  const long long total = (long long)(4 * n - trim) * C * H * p * W * p;
  if (total <= 0) return;
  unpatch_kernel<<<grid_for(total), k_threads, 0, stream>>>(proj, H, W, C, p, trim, total, out);
  launched();
}

void launch_rgb_inject(const bf16* src, const bf16* rgb, int pool, const bf16* w, const bf16* b, const Plane& p,
                       bf16* out, cudaStream_t stream) {
  rgb_inject_kernel<<<grid_for(p.frames * p.pixels()), k_threads, 0, stream>>>(src, rgb, pool, w, b, p, out);
  launched();
}

void launch_conv3(const bf16* in, const bf16* w, const bf16* b, const Plane& in_p, int c_out, int dil, bf16* out,
                  cudaStream_t stream) {
  if (c_out <= 4) launch_tiled(conv3_kernel<4>, 4, in_p.channels * 9, in_p, c_out, stream, in, w, b, in_p, c_out, dil, out);
  else launch_tiled(conv3_kernel<16>, 16, in_p.channels * 9, in_p, c_out, stream, in, w, b, in_p, c_out, dil, out);
}

void launch_dwconv3(const bf16* in, const bf16* w, const bf16* b, const Plane& p, bf16* out, cudaStream_t stream) {
  dwconv3_kernel<<<grid_for(p.elems()), k_threads, 0, stream>>>(in, w, b, p, out);
  launched();
}

void launch_temporal_mix(const bf16* x, const bf16* state, const bf16* w, const bf16* b, const Plane& p, bf16* out,
                         cudaStream_t stream) {
  launch_tiled(temporal_mix_kernel<16>, 16, 3 * p.channels, p, p.channels, stream, x, state, w, b, p, out);
}

void launch_shuffle_up(const bf16* in, const bf16* w, const bf16* b, const Plane& in_p, int c_out, bf16* out,
                       cudaStream_t stream) {
  launch_tiled(shuffle_up_kernel<16>, 16, in_p.channels, in_p, 4 * c_out, stream, in, w, b, in_p, c_out, out);
}

void launch_dw_tail(bf16* x, const bf16* y, const bf16* state, const bf16* tdw, const bf16* pw1, const bf16* pw1_b,
                    const bf16* pw2, const bf16* pw2_b, const Plane& p, cudaStream_t stream) {
  if (p.channels != k_dw_c) throw std::invalid_argument("crispvae: f-level block expects 16 channels");
  dw_tail_kernel<<<grid_for(p.frames * p.pixels()), k_threads, 0, stream>>>(x, y, state, tdw, pw1, pw1_b, pw2, pw2_b, p);
  launched();
}

void launch_finalize(const bf16* base, const bf16* delta, int frames, int H, int W, std::uint8_t* out_u8,
                     float* out_f32, cudaStream_t stream) {
  PixelStats ps{};
  for (int c = 0; c < 3; ++c) ps.mean[c] = k_imagenet_mean[c], ps.stdv[c] = k_imagenet_std[c];
  const long long px = (long long)H * W;
  finalize_kernel<<<grid_for(frames * px), k_threads, 0, stream>>>(base, delta, frames, px, ps, out_u8, out_f32);
  launched();
}

}
