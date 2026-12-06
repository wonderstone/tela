#include "layout/layout.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <stdexcept>
#include <string>

namespace h3::layout {

namespace {

enum class Group { text, audio, video, guide, cond, cond_audio, sheet, ref_audio };
constexpr int group_count = 8;

Group group_of(const Segment& segment) {
  switch (segment.kind) {
    case Kind::text: return Group::text;
    case Kind::audio: return Group::audio;
    case Kind::video: return Group::video;
    case Kind::cond: return Group::cond;
    case Kind::cond_audio: return Group::cond_audio;
    case Kind::ref_audio: return Group::ref_audio;
    case Kind::ref_img: return segment.t > 1 ? Group::guide : Group::sheet;
  }
  throw std::runtime_error("layout: unknown segment kind");
}

bool has_grid(Kind kind) { return kind == Kind::cond || kind == Kind::ref_img || kind == Kind::video; }
bool is_audio(Kind kind) { return kind == Kind::cond_audio || kind == Kind::ref_audio || kind == Kind::audio; }

int phase_of(Kind kind) {
  switch (kind) {
    case Kind::text: return 0;
    case Kind::cond:
    case Kind::cond_audio: return 1;
    case Kind::ref_img:
    case Kind::ref_audio: return 2;
    case Kind::audio: return 3;
    case Kind::video: return 4;
  }
  throw std::runtime_error("layout: unknown segment kind");
}

void check_layout(std::span<const Segment> segments, std::span<const double> positions, std::span<const std::uint8_t> tags) {
  const auto fail = [](std::size_t i, const std::string& what) {
    throw std::runtime_error("layout: segment " + std::to_string(i) + " " + what);
  };
  int row = 0, phase = 0;
  std::array<int, 5> per_phase{};
  for (std::size_t i = 0; i < segments.size(); ++i) {
    const Segment& s = segments[i];
    const int n = s.end - s.begin;
    if (s.begin != row || n <= 0)
      fail(i, "[" + std::to_string(s.begin) + ", " + std::to_string(s.end) + ") is empty or does not continue the rows before it (row " + std::to_string(row) + ")");
    const bool bad_grid = has_grid(s.kind)
        ? (std::min({s.t, s.h, s.w}) <= 0 || (s.is_sparse && (s.kind == Kind::ref_img || s.kind == Kind::cond) ? n > std::int64_t(s.t) * s.h * s.w : std::int64_t(s.t) * s.h * s.w != n))
        : (s.t || s.h || s.w);
    if (bad_grid)
      fail(i, "has the grid " + std::to_string(s.t) + "x" + std::to_string(s.h) + "x" + std::to_string(s.w) + " for " + std::to_string(n) + " rows");
    if (is_audio(s.kind) && n % 2) fail(i, "has an odd number of audio rows");
    if (phase_of(s.kind) < phase) fail(i, "is out of the order PackedLayout packs the kinds in");
    phase = phase_of(s.kind);
    ++per_phase[phase];
    row = s.end;
  }
  if (per_phase[0] != 1 || per_phase[3] > 1 || per_phase[4] != 1)
    throw std::runtime_error("layout: needs exactly one text, at most one audio and one video segment");
  if (positions.size() != std::size_t(row) * 3) throw std::runtime_error("layout: positions must be [rows, 3]");
  if (tags.size() != std::size_t(segments.front().end)) throw std::runtime_error("layout: one tag per text row");
  if (std::any_of(tags.begin(), tags.end(), [](std::uint8_t tag) { return tag > 1; }))
    throw std::runtime_error("layout: a text tag is 1 (text) or 0 (vision pad)");
}

}

Layout regroup(std::span<const Segment> segments, std::span<const double> positions, std::span<const std::uint8_t> tags) {
  check_layout(segments, positions, tags);
  Layout layout;
  layout.rows = segments.back().end;
  layout.segments.assign(segments.begin(), segments.end());
  layout.tags.assign(tags.begin(), tags.end());

  std::array<int, group_count> next{};
  for (const Segment& s : segments) next[int(group_of(s))] += s.end - s.begin;
  const int guide_n = next[int(Group::guide)], sheet_n = next[int(Group::sheet)];
  const int cond_v = next[int(Group::cond)], cond_a = next[int(Group::cond_audio)];
  const int cond_n = cond_v + cond_a;
  const bool has_sparse_cond = std::any_of(segments.begin(), segments.end(),
                                           [](const Segment& s) { return s.kind == Kind::cond && s.is_sparse; });
  layout.reusable_begin = layout.rows - sheet_n - next[int(Group::ref_audio)];
  std::exclusive_scan(next.begin(), next.end(), next.begin(), 0);
  if (cond_n == 0) {
    layout.ref_video_begin = next[int(Group::guide)];
    layout.ref_video_end = layout.ref_video_begin + guide_n + sheet_n;
  } else if (has_sparse_cond && guide_n == 0 && cond_a == 0) {

    layout.ref_video_begin = next[int(Group::cond)];
    layout.ref_video_end = layout.ref_video_begin + cond_v + sheet_n;
  } else if (guide_n == 0) {
    layout.ref_video_begin = next[int(Group::sheet)];
    layout.ref_video_end = layout.ref_video_begin + sheet_n;
  } else {
    layout.ref_video_begin = next[int(Group::guide)];
    layout.ref_video_end = layout.ref_video_begin + guide_n;
  }

  layout.engine_row.resize(layout.rows);
  layout.positions.resize(positions.size());
  for (const Segment& s : segments) {
    int& to = next[int(group_of(s))];
    for (int row = s.begin; row < s.end; ++row, ++to) {
      layout.engine_row[row] = to;
      std::copy_n(positions.begin() + std::size_t(row) * 3, 3, layout.positions.begin() + std::size_t(to) * 3);
    }
  }
  return layout;
}

}
