#include "models/qwen3_tts/speaker_encoder.h"

#include "core/bump.h"
#include "core/check.h"
#include "kernels/linear/blas.h"
#include "models/qwen3_tts/ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::qwen3_tts {
namespace {

constexpr double k_pi = 3.14159265358979323846;

std::uint16_t read_u16_le(const std::byte* p) {
  std::uint16_t v = 0;
  std::memcpy(&v, p, 2);
  return v;
}

std::uint32_t read_u32_le(const std::byte* p) {
  std::uint32_t v = 0;
  std::memcpy(&v, p, 4);
  return v;
}

double slaney_hz_to_mel(double freq) {
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;
  const double logstep = std::log(6.4) / 27.0;
  return (freq >= min_log_hz) ? (min_log_mel + std::log(freq / min_log_hz) / logstep) : (freq / f_sp);
}

double slaney_mel_to_hz(double mel) {
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;
  const double logstep = std::log(6.4) / 27.0;
  return (mel >= min_log_mel) ? (min_log_hz * std::exp(logstep * (mel - min_log_mel))) : (f_sp * mel);
}

std::vector<float> build_slaney_mel_matrix(int sr, int n_fft, int n_mels, double fmin, double fmax) {
  const int n_freqs = n_fft / 2 + 1;
  std::vector<double> fft_freqs(n_freqs);
  for (int i = 0; i < n_freqs; ++i) fft_freqs[i] = double(i) * (double(sr) / double(n_fft));

  const double m_min = slaney_hz_to_mel(fmin);
  const double m_max = slaney_hz_to_mel(fmax);
  std::vector<double> f_pts(n_mels + 2);
  for (int i = 0; i < n_mels + 2; ++i) {
    const double m = m_min + (m_max - m_min) * double(i) / double(n_mels + 1);
    f_pts[i] = slaney_mel_to_hz(m);
  }

  std::vector<float> mat(std::size_t(n_mels) * n_freqs, 0.0f);
  for (int m = 0; m < n_mels; ++m) {
    const double f0 = f_pts[m], f1 = f_pts[m + 1], f2 = f_pts[m + 2];
    const double enorm = 2.0 / (f2 - f0);
    for (int k = 0; k < n_freqs; ++k) {
      const double f = fft_freqs[k];
      const double lower = (f - f0) / (f1 - f0);
      const double upper = (f2 - f) / (f2 - f1);
      const double w = std::max(0.0, std::min(lower, upper)) * enorm;
      mat[std::size_t(m) * n_freqs + k] = static_cast<float>(w);
    }
  }
  return mat;
}

void fft_radix2_inplace(std::vector<double>& re, std::vector<double>& im) {
  const int n = static_cast<int>(re.size());
  for (int i = 1, j = 0; i < n; ++i) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  for (int len = 2; len <= n; len <<= 1) {
    const double ang = -2.0 * k_pi / double(len);
    const double wlen_r = std::cos(ang);
    const double wlen_i = std::sin(ang);
    for (int i = 0; i < n; i += len) {
      double wr = 1.0, wi = 0.0;
      const int half = len >> 1;
      for (int j = 0; j < half; ++j) {
        const int u = i + j;
        const int v = u + half;
        const double tr = re[v] * wr - im[v] * wi;
        const double ti = re[v] * wi + im[v] * wr;
        re[v] = re[u] - tr;
        im[v] = im[u] - ti;
        re[u] += tr;
        im[u] += ti;
        const double nwr = wr * wlen_r - wi * wlen_i;
        wi = wr * wlen_i + wi * wlen_r;
        wr = nwr;
      }
    }
  }
}

std::vector<float> resample_linear_sinc(const std::vector<float>& src, int src_sr, int dst_sr) {
  if (src_sr == dst_sr || src.empty()) return src;
  const double ratio = double(dst_sr) / double(src_sr);
  const std::size_t dst_len = std::max<std::size_t>(1, static_cast<std::size_t>(std::llround(src.size() * ratio)));
  std::vector<float> dst(dst_len, 0.0f);
  constexpr int k_taps = 16;
  const double cutoff = std::min(1.0, ratio);
  for (std::size_t i = 0; i < dst_len; ++i) {
    const double center = double(i) / ratio;
    const int k0 = static_cast<int>(std::floor(center)) - k_taps + 1;
    const int k1 = static_cast<int>(std::floor(center)) + k_taps;
    double acc = 0.0, wsum = 0.0;
    for (int k = k0; k <= k1; ++k) {
      if (k < 0 || k >= static_cast<int>(src.size())) continue;
      const double x = (center - double(k)) * cutoff;
      const double sinc = (std::abs(x) < 1e-8) ? 1.0 : (std::sin(k_pi * x) / (k_pi * x));
      const double u = (double(k) - center) / double(k_taps);
      const double win = (std::abs(u) <= 1.0) ? (0.5 * (1.0 + std::cos(k_pi * u))) : 0.0;
      const double w = sinc * win * cutoff;
      acc += double(src[k]) * w;
      wsum += w;
    }
    dst[i] = (wsum > 1e-8) ? static_cast<float>(acc / wsum) : 0.0f;
  }
  return dst;
}

}  // namespace

std::vector<float> read_wav_resampled_f32(const std::filesystem::path& path, int target_sr) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("qwen3_tts: cannot open wav " + path.string());
  const std::size_t size = static_cast<std::size_t>(in.tellg());
  in.seekg(0);
  std::vector<std::byte> raw(size);
  if (size > 0 && !in.read(reinterpret_cast<char*>(raw.data()), size)) {
    throw std::runtime_error("qwen3_tts: failed reading wav " + path.string());
  }
  if (size < 44 || std::memcmp(raw.data(), "RIFF", 4) != 0 || std::memcmp(raw.data() + 8, "WAVE", 4) != 0) {
    throw std::runtime_error("qwen3_tts: invalid RIFF/WAVE header: " + path.string());
  }

  std::uint16_t audio_fmt = 0;
  std::uint16_t channels = 0;
  std::uint32_t sr = 0;
  std::uint16_t bits = 0;
  std::size_t data_off = 0;
  std::size_t data_bytes = 0;

  std::size_t pos = 12;
  while (pos + 8 <= size) {
    const std::uint32_t csize = read_u32_le(raw.data() + pos + 4);
    const std::size_t body = pos + 8;
    if (body + csize > size) break;
    if (std::memcmp(raw.data() + pos, "fmt ", 4) == 0 && csize >= 16) {
      audio_fmt = read_u16_le(raw.data() + body + 0);
      channels = read_u16_le(raw.data() + body + 2);
      sr = read_u32_le(raw.data() + body + 4);
      bits = read_u16_le(raw.data() + body + 14);
      if (audio_fmt == 0xFFFEu && csize >= 40) {
        audio_fmt = read_u16_le(raw.data() + body + 24);
      }
    } else if (std::memcmp(raw.data() + pos, "data", 4) == 0) {
      data_off = body;
      data_bytes = csize;
    }
    pos = body + csize + (csize & 1u);
  }

  if (channels == 0 || sr == 0 || data_bytes == 0) {
    throw std::runtime_error("qwen3_tts: missing fmt/data chunks in " + path.string());
  }

  const std::size_t bytes_per_sample = bits / 8;
  const std::size_t frame_bytes = std::size_t(channels) * bytes_per_sample;
  if (frame_bytes == 0) throw std::runtime_error("qwen3_tts: unsupported wav sample depth");
  const std::size_t n_frames = data_bytes / frame_bytes;
  std::vector<float> mono(n_frames, 0.0f);
  const std::byte* dp = raw.data() + data_off;

  for (std::size_t i = 0; i < n_frames; ++i) {
    double sum = 0.0;
    for (int ch = 0; ch < channels; ++ch) {
      const std::byte* sp = dp + i * frame_bytes + std::size_t(ch) * bytes_per_sample;
      if (audio_fmt == 1 && bits == 16) {
        std::int16_t v = 0;
        std::memcpy(&v, sp, 2);
        sum += double(v) / 32768.0;
      } else if (audio_fmt == 1 && bits == 24) {
        const auto* u = reinterpret_cast<const std::uint8_t*>(sp);
        std::int32_t v = static_cast<std::int32_t>(u[0] | (u[1] << 8) | (u[2] << 16));
        if (v & 0x800000) v |= ~0xFFFFFF;
        sum += double(v) / 8388608.0;
      } else if (audio_fmt == 1 && bits == 32) {
        std::int32_t v = 0;
        std::memcpy(&v, sp, 4);
        sum += double(v) / 2147483648.0;
      } else if (audio_fmt == 3 && bits == 32) {
        float v = 0.0f;
        std::memcpy(&v, sp, 4);
        sum += double(v);
      } else {
        throw std::runtime_error("qwen3_tts: unsupported WAV format");
      }
    }
    mono[i] = static_cast<float>(sum / double(channels));
  }

  if (static_cast<int>(sr) != target_sr) {
    return resample_linear_sinc(mono, static_cast<int>(sr), target_sr);
  }
  return mono;
}

std::vector<float> compute_mel_spectrogram_f32(const float* wav, int num_samples, int& out_frames) {
  constexpr int n_fft = 1024;
  constexpr int win_size = 1024;
  constexpr int hop_size = 256;
  constexpr int n_mels = 128;
  constexpr int sr = 24000;
  constexpr int pad = (n_fft - hop_size) / 2;  // 384

  if (num_samples <= 0) throw std::invalid_argument("qwen3_tts: empty reference audio");

  const int padded_len = num_samples + 2 * pad;
  std::vector<float> y_pad(padded_len);
  for (int i = 0; i < padded_len; ++i) {
    int s = i - pad;
    if (num_samples == 1) {
      s = 0;
    } else {
      while (s < 0 || s >= num_samples) {
        if (s < 0) s = -s;
        if (s >= num_samples) s = 2 * (num_samples - 1) - s;
      }
    }
    y_pad[i] = wav[s];
  }

  out_frames = (padded_len - n_fft) / hop_size + 1;
  if (out_frames <= 0) throw std::invalid_argument("qwen3_tts: reference audio too short for mel");

  static const std::vector<float> mel_basis = build_slaney_mel_matrix(sr, n_fft, n_mels, 0.0, 12000.0);
  std::vector<double> hann(win_size);
  for (int i = 0; i < win_size; ++i) {
    hann[i] = 0.5 * (1.0 - std::cos(2.0 * k_pi * double(i) / double(win_size)));
  }

  const int n_freqs = n_fft / 2 + 1;  // 513
  std::vector<double> re(n_fft), im(n_fft), mag(n_freqs);
  std::vector<float> mel_tc(std::size_t(out_frames) * n_mels, 0.0f);

  for (int t = 0; t < out_frames; ++t) {
    const int base = t * hop_size;
    for (int k = 0; k < n_fft; ++k) {
      re[k] = double(y_pad[base + k]) * hann[k];
      im[k] = 0.0;
    }
    fft_radix2_inplace(re, im);
    for (int f = 0; f < n_freqs; ++f) {
      mag[f] = std::sqrt(re[f] * re[f] + im[f] * im[f] + 1e-9);
    }
    for (int m = 0; m < n_mels; ++m) {
      double acc = 0.0;
      const float* mb = mel_basis.data() + std::size_t(m) * n_freqs;
      for (int f = 0; f < n_freqs; ++f) acc += double(mb[f]) * mag[f];
      mel_tc[std::size_t(t) * n_mels + m] = static_cast<float>(std::log(std::max(acc, 1e-5)));
    }
  }
  return mel_tc;
}

void SpeakerEncoderRunner::init(int enc_dim, int max_mel_frames) {
  release();
  enc_dim_ = enc_dim;
  ensure_capacity(std::max(1, max_mel_frames), enc_dim);
  initialized_ = true;
}

void SpeakerEncoderRunner::ensure_capacity(int frames, int enc_dim) {
  if (frames <= max_frames_ && enc_dim == enc_dim_ && arena_.capacity() > 0) return;
  max_frames_ = std::max(frames, 512);
  enc_dim_ = enc_dim;

  auto measure = [&](Bump& b) {
    b.alloc<float>(std::size_t(128) * max_frames_);
    b.alloc<float>(std::size_t(1536) * max_frames_);
    b.alloc<float>(std::size_t(512) * max_frames_);
    b.alloc<float>(std::size_t(512) * max_frames_);
    b.alloc<float>(std::size_t(512) * max_frames_);
    b.alloc<float>(std::size_t(64) * max_frames_);
    b.alloc<float>(512);
    b.alloc<float>(128);
    b.alloc<float>(std::size_t(1536) * max_frames_);
    b.alloc<float>(std::size_t(4608) * max_frames_);
    b.alloc<float>(std::size_t(128) * max_frames_);
    b.alloc<float>(std::size_t(1536) * max_frames_);
    b.alloc<float>(3072);
    b.alloc<float>(enc_dim_);
    b.alloc<float>(max_col_floats_);
    b.alloc<std::byte>(blas_ws_bytes_);
  };

  Bump wb = Bump::measure();
  measure(wb);
  arena_.resize(wb.bytes());

  Bump wp = Bump::over(arena_.at(0), arena_.capacity());
  x0_ct_ = wp.alloc<float>(std::size_t(128) * max_frames_);
  b_out_ = wp.alloc<float>(std::size_t(1536) * max_frames_);
  h_a_ = wp.alloc<float>(std::size_t(512) * max_frames_);
  h_b_ = wp.alloc<float>(std::size_t(512) * max_frames_);
  h_c_ = wp.alloc<float>(std::size_t(512) * max_frames_);
  res64_tmp_ = wp.alloc<float>(std::size_t(64) * max_frames_);
  se_vec_ = wp.alloc<float>(512);
  se_mid_ = wp.alloc<float>(128);
  mfa_ct_ = wp.alloc<float>(std::size_t(1536) * max_frames_);
  asp_in_ = wp.alloc<float>(std::size_t(4608) * max_frames_);
  asp_mid_ = wp.alloc<float>(std::size_t(128) * max_frames_);
  asp_att_ = wp.alloc<float>(std::size_t(1536) * max_frames_);
  asp_pool_ = wp.alloc<float>(3072);
  fc_out_ = wp.alloc<float>(enc_dim_);
  col_buf_ = wp.alloc<float>(max_col_floats_);
  blas_ws_ = wp.alloc<std::byte>(blas_ws_bytes_);
}

void SpeakerEncoderRunner::release() {
  initialized_ = false;
  max_frames_ = 0;
  arena_.release();
}

void SpeakerEncoderRunner::run_conv1d_reflect(const float* x_ct, const Conv1dF32& conv, int t_len,
                                              float* out_ct, cudaStream_t stream) {
  if (conv.kernel_size == 1) {
    linear::sgemm_rm(false, false, conv.out_c, t_len, conv.in_c, 1.0f,
                     conv.weight, conv.in_c, x_ct, t_len, 0.0f, out_ct, t_len,
                     false, blas_ws_, blas_ws_bytes_, stream);
  } else {
    const int k_eff = (conv.kernel_size - 1) * conv.dilation + 1;
    const int left_pad = k_eff / 2;
    const std::size_t k_dim = std::size_t(conv.in_c) * conv.kernel_size;
    const int max_t_strip = std::max(1, static_cast<int>(max_col_floats_ / k_dim));
    for (int t0 = 0; t0 < t_len; t0 += max_t_strip) {
      const int tc = std::min(max_t_strip, t_len - t0);
      ops::conv1d_pad_im2col_f32(x_ct, conv.in_c, t_len, t0, tc, conv.kernel_size, 1, conv.dilation,
                                 left_pad, ops::ConvPadMode::reflect, col_buf_, stream);
      linear::sgemm_rm(false, false, conv.out_c, tc, conv.in_c * conv.kernel_size, 1.0f,
                       conv.weight, conv.in_c * conv.kernel_size, col_buf_, tc, 0.0f,
                       out_ct + t0, t_len, false, blas_ws_, blas_ws_bytes_, stream);
    }
  }
  if (conv.bias != nullptr) ops::add_bias_ct_f32(out_ct, conv.bias, conv.out_c, t_len, stream);
}

void SpeakerEncoderRunner::run_tdnn(const float* x_ct, const Conv1dF32& conv, int t_len,
                                    float* out_ct, cudaStream_t stream) {
  run_conv1d_reflect(x_ct, conv, t_len, out_ct, stream);
  ops::relu_inplace_f32(out_ct, std::size_t(conv.out_c) * t_len, stream);
}

std::vector<float> SpeakerEncoderRunner::encode_mel(const Weights& weights, const float* mel_tc, int frames,
                                                    cudaStream_t stream) {
  if (!weights.has_speaker_encoder) {
    throw std::runtime_error("qwen3_tts: model has no speaker_encoder weights");
  }
  const auto& se = weights.speaker_encoder;
  const int enc_dim = se.fc.out_c;
  ensure_capacity(frames, enc_dim);

  // Use col_buf_ temporarily to upload mel_tc [frames, 128] and transpose -> x0_ct_ [128, frames].
  CUDA_CHECK(cudaMemcpyAsync(col_buf_, mel_tc, std::size_t(frames) * 128 * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  ops::transpose_tc_to_ct_f32(col_buf_, x0_ct_, frames, 128, stream);

  // Initial TDNN block 0: [128, T] -> [512, T] in h_a_
  run_tdnn(x0_ct_, se.block0, frames, h_a_, stream);

  // 3x SE-Res2Net blocks; save outputs directly into b_out_ [3, 512, T] = [1536, T]
  float* res_cur = h_a_;
  for (int bi = 0; bi < 3; ++bi) {
    const auto& blk = se.se_res2[bi];
    float* blk_out = b_out_ + std::size_t(bi) * 512 * frames;
    run_tdnn(res_cur, blk.tdnn1, frames, h_b_, stream);

    // Res2Net scale=8 (64 channels each) into h_c_
    const int part_c = 64;
    const std::size_t part_elems = std::size_t(part_c) * frames;
    CUDA_CHECK(cudaMemcpyAsync(h_c_, h_b_, part_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    for (int s = 1; s < 8; ++s) {
      const float* src_s = h_b_ + std::size_t(s) * part_elems;
      float* dst_s = h_c_ + std::size_t(s) * part_elems;
      if (s == 1) {
        run_tdnn(src_s, blk.res2net.convs[0], frames, dst_s, stream);
      } else {
        CUDA_CHECK(cudaMemcpyAsync(res64_tmp_, src_s, part_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        ops::f32_add_inplace(res64_tmp_, h_c_ + std::size_t(s - 1) * part_elems, part_elems, stream);
        run_tdnn(res64_tmp_, blk.res2net.convs[s - 1], frames, dst_s, stream);
      }
    }

    run_tdnn(h_c_, blk.tdnn2, frames, blk_out, stream);

    // Squeeze-Excitation
    ops::reduce_mean_ct_f32(blk_out, 512, frames, se_vec_, stream);
    run_tdnn(se_vec_, blk.se_conv1, 1, se_mid_, stream);
    run_conv1d_reflect(se_mid_, blk.se_conv2, 1, se_vec_, stream);
    ops::sigmoid_scale_ct_f32(blk_out, se_vec_, 512, frames, stream);

    // Residual add
    ops::f32_add_inplace(blk_out, res_cur, std::size_t(512) * frames, stream);
    res_cur = blk_out;
  }

  // MFA: b_out_ [1536, T] -> mfa_ct_ [1536, T]
  run_tdnn(b_out_, se.mfa, frames, mfa_ct_, stream);

  // ASP
  ops::asp_cat_stats_f32(mfa_ct_, 1536, frames, asp_in_, stream);
  run_conv1d_reflect(asp_in_, se.asp_tdnn, frames, asp_mid_, stream);
  ops::relu_inplace_f32(asp_mid_, std::size_t(128) * frames, stream);
  ops::tanh_inplace_f32(asp_mid_, std::size_t(128) * frames, stream);
  run_conv1d_reflect(asp_mid_, se.asp_conv, frames, asp_att_, stream);
  ops::asp_weighted_pool_f32(asp_att_, mfa_ct_, 1536, frames, asp_pool_, stream);

  // Final FC [3072] -> [enc_dim]
  run_conv1d_reflect(asp_pool_, se.fc, 1, fc_out_, stream);

  std::vector<float> spk_emb(enc_dim);
  CUDA_CHECK(cudaMemcpyAsync(spk_emb.data(), fc_out_, std::size_t(enc_dim) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return spk_emb;
}

std::vector<float> SpeakerEncoderRunner::encode_wav(const Weights& weights, const float* wav_24k, int num_samples,
                                                    cudaStream_t stream) {
  int frames = 0;
  const auto mel = compute_mel_spectrogram_f32(wav_24k, num_samples, frames);
  return encode_mel(weights, mel.data(), frames, stream);
}

}  // namespace h3::qwen3_tts
