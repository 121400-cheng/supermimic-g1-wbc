#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include "g1_realtime_controller.hpp"

namespace supermimic {

// Estimate readout offsets at an independently known, stationary fixture pose.
// The reference is never inferred from these samples. Not for free standing.
class JointReference {
 public:
  using Angles = std::array<float, kNumJoints>;
  explicit JointReference(const Angles& fixture) : fixture_(fixture) {
    for (float q : fixture) if (!std::isfinite(q)) throw std::invalid_argument("Invalid fixture");
  }
  void observe(const G1LowState& state) {
    if (count_ && (state.timestamp_us <= last_ || state.timestamp_us - last_ != 2000))
      throw std::invalid_argument("Nonconsecutive fixture samples");
    for (int j=0; j<kNumJoints; ++j)
      if (!std::isfinite(state.q[j]) || !std::isfinite(state.dq[j]) ||
          std::abs(state.dq[j]) > .35 || std::abs(state.q[j]-fixture_[j]) > .06)
        throw std::invalid_argument("Unstable fixture sample");
    last_ = state.timestamp_us;
    ++count_;
    for (int j=0; j<kNumJoints; ++j) {
      const double error = state.q[j] - fixture_[j] - mean_[j];
      mean_[j] += error / count_;
      m2_[j] += error * (state.q[j] - fixture_[j] - mean_[j]);
    }
  }
  Angles correction() const {
    if (count_ < 1000) throw std::invalid_argument("Insufficient fixture samples");
    Angles result{};
    for (int j=0; j<kNumJoints; ++j) {
      if (m2_[j] > (count_-1)*.005*.005 || std::abs(mean_[j]) > .025)
        throw std::invalid_argument("Check fixture reference and stability");
      result[j] = static_cast<float>(mean_[j]);
    }
    return result;
  }
 private:
  Angles fixture_;
  std::array<double, kNumJoints> mean_{}, m2_{};
  uint64_t last_{};
  unsigned count_{};
};

// Call once per acquired scan, before transport. The minimum range is a
// valid reading. Invalid samples never advance a cell's acquisition time.
class ScanHistory {
 public:
  using Grid = std::array<float, kHeightScanDim>;
  using Mask = std::array<bool, kHeightScanDim>;
  void reset() noexcept { *this = {}; }
  Grid update(uint64_t now, const Grid& raw, const Mask& valid) {
    if (last_ && now <= *last_) throw std::invalid_argument("Repeated or reversed scan time");
    last_ = now;
    Grid result{};
    for (int i=0; i<kHeightScanDim; ++i) {
      if (valid[i] && std::isfinite(raw[i])) {
        stamp_[i] = now;
        value_[i] = std::clamp(raw[i], -.60f, .50f);
      }
      if (stamp_[i] && now - *stamp_[i] <= 40000) result[i] = value_[i];
    }
    return result;
  }
 private:
  std::array<std::optional<uint64_t>, kHeightScanDim> stamp_{};
  std::optional<uint64_t> last_{};
  Grid value_{};
};
}  // namespace supermimic
