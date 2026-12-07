#pragma once

#include <cstdint>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::yue2::abc {

struct Rat {
  std::int64_t num = 0;
  std::int64_t den = 1;

  Rat() = default;
  Rat(std::int64_t n, std::int64_t d = 1) : num(n), den(d) { normalize(); }

  void normalize() {
    if (den < 0) {
      num = -num;
      den = -den;
    }
    if (den == 0) return;
    const std::int64_t g = std::gcd(num < 0 ? -num : num, den);
    if (g > 1) {
      num /= g;
      den /= g;
    }
  }

  Rat operator+(const Rat& o) const {
    const std::int64_t g = std::gcd(den, o.den);
    return Rat(num * (o.den / g) + o.num * (den / g), (den / g) * o.den);
  }
  Rat operator-(const Rat& o) const {
    const std::int64_t g = std::gcd(den, o.den);
    return Rat(num * (o.den / g) - o.num * (den / g), (den / g) * o.den);
  }
  Rat operator*(const Rat& o) const {
    const std::int64_t g1 = std::gcd(num < 0 ? -num : num, o.den);
    const std::int64_t g2 = std::gcd(o.num < 0 ? -o.num : o.num, den);
    return Rat((num / g1) * (o.num / g2), (den / g2) * (o.den / g1));
  }
  Rat operator/(const Rat& o) const { return (*this) * Rat(o.den, o.num); }
  bool operator==(const Rat& o) const { return num == o.num && den == o.den; }
  bool operator!=(const Rat& o) const { return !(*this == o); }
  bool operator<(const Rat& o) const {
    const std::int64_t g = std::gcd(den, o.den);
    return num * (o.den / g) < o.num * (den / g);
  }
  bool operator<=(const Rat& o) const { return !(o < *this); }
  bool operator>(const Rat& o) const { return o < *this; }
  bool operator>=(const Rat& o) const { return !(*this < o); }
  double to_double() const { return static_cast<double>(num) / static_cast<double>(den); }
};

struct NoteEvent {
  Rat onset;
  int pitch = 60;
  Rat duration;
  bool operator==(const NoteEvent& o) const {
    return onset == o.onset && pitch == o.pitch && duration == o.duration;
  }
  bool operator<(const NoteEvent& o) const {
    if (onset != o.onset) return onset < o.onset;
    if (pitch != o.pitch) return pitch < o.pitch;
    return duration < o.duration;
  }
};

struct ChordEvent {
  Rat onset;
  std::string symbol;
};

struct KeyEvent {
  Rat onset;
  std::string key;
  bool operator==(const KeyEvent& o) const { return onset == o.onset && key == o.key; }
};

struct BarSpan {
  Rat start;
  Rat length;
  int meter_n = 4;
  int meter_d = 4;
  bool operator==(const BarSpan& o) const {
    return start == o.start && length == o.length && meter_n == o.meter_n && meter_d == o.meter_d;
  }
};

struct Voice {
  int meter_n = 4;
  int meter_d = 4;
  std::string key;
  Rat time{0, 1};
  std::vector<NoteEvent> notes;
  std::vector<BarSpan> bars;
  std::vector<ChordEvent> chords;
  std::vector<KeyEvent> keys;
  bool has_pending = false;
  int pending_pitch = 0;
  int pending_written = 0;
};

struct Score {
  std::string text;
  Rat unit{1, 32};
  int bpm = 120;
  Voice vocal;
  Voice ins;
  // line_index -> 0 (Vocal) or 1 (Ins) or -1
  std::vector<int> music_line_voice;
};

struct TransferSummary {
  int vocal_notes_moved = 0;
  int ins_notes_before = 0;
  int ins_notes_after = 0;
  int ins_notes_overlapped = 0;
  bool has_chords = false;
  double nominal_duration_seconds = 0.0;
};

Score parse_abc(std::string_view text);
double nominal_duration_seconds(const Score& score);
void validate_instrumental_score(std::string_view text);
std::string lyric_tags_for_abc(std::string_view text);
std::string strip_chords(std::string_view text, std::string_view keep_voice = "both");

std::string convert_vocal_to_ins(std::string_view text, bool overlap_vocal, bool keep_chords,
                                 TransferSummary* summary = nullptr);

struct TrimResult {
  bool ok = false;
  std::string trimmed_abc;
  double original_seconds = 0.0;
  double trimmed_seconds = 0.0;
  std::vector<std::string> kept_sections;
  std::vector<std::string> dropped_sections;
  std::string error;
};

TrimResult trim_sections_to_target(std::string_view text, double target_seconds);

}  // namespace h3::yue2::abc
