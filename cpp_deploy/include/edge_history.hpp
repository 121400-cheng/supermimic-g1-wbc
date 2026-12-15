#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace supermimic {

// Called once at the 50 Hz observation boundary, never from the inference worker.
// An acquisition can contribute at most once, even if the scanner is slower.
// Distances are in metres relative to the current pelvis along the scan centreline.
class EdgeHistory {
 public:
  using Edges = std::array<float, 2>;
  static constexpr Edges kUnavailable{-9.f, -9.f};
  static constexpr uint64_t kMaxAgeUs = 60'000;
  static constexpr uint64_t kMaxGapUs = 40'000;
  static constexpr uint64_t kWindowUs = 80'000;
  static constexpr float kPitch = .175f;

  void reset() noexcept { count_ = 0; }

  Edges update(const float* scan, float vx, uint64_t now_us,
               std::optional<uint64_t> scan_stamp_us) noexcept {
    if (!scan || !scan_stamp_us || *scan_stamp_us > now_us ||
        now_us - *scan_stamp_us > kMaxAgeUs || !(vx > .34f && vx < 1.18f)) {
      return invalidate();
    }
    const auto t = *scan_stamp_us;
    const auto raw = measure(scan);
    if (raw == kUnavailable) return invalidate();
    if (count_ && (now_us <= last_now_ || t < frames_[0].stamp)) return invalidate();
    if (count_ && (now_us - last_now_ > kMaxGapUs || t - frames_[0].stamp > kMaxGapUs)) reset();
    last_now_ = now_us;
    if (count_ && t == frames_[0].stamp) {
      if (raw != frames_[0].edge) return invalidate();
    } else {
      count_ = std::min(count_ + 1, frames_.size());
      for (size_t i = count_ - 1; i > 0; --i) frames_[i] = frames_[i - 1];
      frames_[0] = {raw, vx, t};
    }

    Edges out{};
    for (size_t side = 0; side < 2; ++side) {
      double distance = static_cast<double>(now_us - t) * 1e-6 * frames_[0].vx;
      const double initial = raw[side] - distance;
      double sum = initial;
      size_t n = 1;
      // A depression clipped at the back of the grid has no measured entry lip.
      if (side == 1 || raw[side] > -.30f) {
        for (size_t i = 1; i < count_; ++i) {
          const auto& f = frames_[i];
          if (now_us - f.stamp > kWindowUs || (side == 0 && f.edge[0] <= -.30f)) break;
          distance += static_cast<double>(frames_[i - 1].stamp - f.stamp) * 1e-6 * f.vx;
          const double shifted = f.edge[side] - distance;
          if (std::abs(shifted - initial) > 1.5 * kPitch) break;
          sum += shifted;
          ++n;
        }
      }
      out[side] = static_cast<float>(sum / static_cast<double>(n));
    }
    return out[0] < out[1] ? out : invalidate();
  }

 private:
  struct Frame {
    Edges edge{};
    float vx{};
    uint64_t stamp{};
  };
  std::array<Frame, 5> frames_{};
  size_t count_{};
  uint64_t last_now_{};

  Edges invalidate() noexcept {
    reset();
    return kUnavailable;
  }

  static Edges measure(const float* scan) noexcept {
    int first = -1, last = -1, count = 0;
    std::array<bool, 9> deck{};
    for (int c = 0; c < 9; ++c) {
      int deep = 0, high = 0;
      for (int r = 1; r <= 5; ++r) {
        const float z = scan[9 * r + c];
        if (!std::isfinite(z)) return kUnavailable;
        deep += z < -.38f;
        high += z > -.18f;
      }
      deck[c] = high >= 3;
      if (deep >= 3) {
        if (first < 0) first = c;
        last = c;
        ++count;
      }
    }
    if (count == 0 || count > 3 || last - first + 1 != count || last == 8 || !deck[last + 1])
      return kUnavailable;
    return {(static_cast<float>(first) - .5f) * kPitch - .30f,
            (static_cast<float>(last) + .5f) * kPitch - .30f};
  }
};

}  // namespace supermimic
