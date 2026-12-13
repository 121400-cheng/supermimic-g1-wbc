#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "g1_realtime_controller.hpp"

namespace supermimic {

// Requires a known stationary fixture. Even perfect gyro samples cannot
// distinguish slow constant platform rotation from a constant bias.
class StationaryGyro {
 public:
  using Bias = std::array<float, 3>;
  static constexpr unsigned samples = 2000;  // Four seconds at 500 Hz.
  static constexpr unsigned block = 200, blocks = 50;

  explicit StationaryGyro(bool checked = false) : checked_(checked) {}
  unsigned required() const { return checked_ ? block * blocks : samples; }

  void observe(const G1LowState& s) {
    if (n_ >= required() || (n_ && (s.timestamp_us <= stamp_ || s.timestamp_us - stamp_ != 2000)))
      throw std::invalid_argument("Invalid calibration window");
    for (float v : s.dq)
      if (!std::isfinite(v) || std::abs(v) > 0.35)
        throw std::invalid_argument("Joint motion during stationary calibration");
    for (float w : s.imu_ang_vel)
      if (!std::isfinite(w) || std::abs(w) > 0.15)
        throw std::invalid_argument("Invalid angular rate during calibration");
    ++n_;
    stamp_ = s.timestamp_us;
    for (int i = 0; i < 3; ++i) {
      const double delta = s.imu_ang_vel[i] - mean_[i];
      mean_[i] += delta / n_;
      m2_[i] += delta * (s.imu_ang_vel[i] - mean_[i]);
      if (checked_) segment_[(n_ - 1) / block][i] += static_cast<double>(s.imu_ang_vel[i]) / block;
    }
  }

  Bias bias() const {
    if (n_ != required()) throw std::invalid_argument("Incomplete gyro calibration");
    Bias result{};
    for (int i = 0; i < 3; ++i) {
      if (std::abs(mean_[i]) > 0.05 || m2_[i] > (n_-1)*0.035*0.035)
        throw std::invalid_argument("Stationary gyro assumptions violated");
      if (checked_) {
        // Use 0.4 s block means. These are engineering thresholds for the
        // simulated noise model, not confidence bounds on physical drift.
        double spread = 0, change = 0;
        for (unsigned j = 0; j < blocks; ++j) {
          const auto error = segment_[j][i] - mean_[i];
          spread += error * error;
          change += (j < blocks / 2 ? -1 : 1) * segment_[j][i];
        }
        const double se = std::sqrt(spread / (blocks * (blocks - 1)));
        if (se > 0.00035 || std::abs(2 * change / blocks) > 0.0015)
          throw std::invalid_argument("Unstable stationary gyro blocks");
        if (std::abs(mean_[i]) <= 3 * se) continue;
      }
      result[i] = static_cast<float>(mean_[i]);
    }
    return result;
  }

 private:
  bool checked_;
  std::array<std::array<double, 3>, blocks> segment_{};
  unsigned n_{};
  uint64_t stamp_{};
  std::array<double, 3> mean_{}, m2_{};
};

}  // namespace supermimic
