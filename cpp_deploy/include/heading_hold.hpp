#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include "g1_realtime_controller.hpp"

namespace supermimic {

// Relative heading for short, upright straight-line commands. No global yaw measurement.
// Gyro and gravity must share the body frame. Reset on episode boundaries/commanded turns.
class HeadingHold {
 public:
  Command4D update(const G1LowState& state, Command4D cmd) noexcept {
    const auto& g = state.projected_gravity;
    const auto& w = state.imu_ang_vel;
    const double cos_pitch_sq = g[1] * g[1] + g[2] * g[2];
    if (std::abs(cmd.wz) > 1e-4f || !(cos_pitch_sq > 0.25)) {
      reset();
      return cmd;
    }
    // ZYX yaw rate from body angular rates and R^T [0,0,-1].
    const double rate = -(g[1] * w[1] + g[2] * w[2]) / cos_pitch_sq;
    const auto stamp = state.timestamp_us;
    if (previous_ && stamp > *previous_ && stamp - *previous_ <= 60000)
      yaw_ += 0.5 * (rate + previous_rate_) * (stamp - *previous_) * 1e-6;
    previous_ = stamp;
    previous_rate_ = rate;
    cmd.wz = static_cast<float>(std::clamp(-1.6 * yaw_, -0.85, 0.85));
    return cmd;
  }

  void reset() noexcept {
    previous_.reset();
    previous_rate_ = yaw_ = 0;
  }
  double relative_yaw() const noexcept { return yaw_; }

 private:
  std::optional<uint64_t> previous_;
  double previous_rate_{0}, yaw_{0};
};

}  // namespace supermimic
