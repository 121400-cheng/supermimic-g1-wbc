#pragma once

#include <cstdint>
#include <optional>

#include "g1_odometry.hpp"

namespace supermimic {

// Optional outer loop for short, straight walking. Inputs are delayed sensors, the
// desired twist and the IMU heading estimate. No simulator pose or delay settings.
class StrideFeedback {
 public:
  struct Config {
    double speed_gain{0.8}, lateral_gain{0.85};
    // Optional terrain intervention. Zero speed disables it.
    double crossing_speed{0}, crossing_height{0.73}, approach{0.75};
  };

  StrideFeedback(const std::array<std::string, kNumJoints>& names, Config cfg)
      : odom_(names), cfg_(cfg) {
    if (!(cfg.speed_gain >= 0 && cfg.speed_gain <= 2 && cfg.lateral_gain >= 0 && cfg.lateral_gain <= 3 &&
          cfg.crossing_speed >= 0 && cfg.crossing_speed <= 1.2 &&
          cfg.crossing_height >= 0.55 && cfg.crossing_height <= 0.76 &&
          cfg.approach >= 0.2 && cfg.approach <= 1.11))
      throw std::invalid_argument("Invalid stride feedback settings");
  }

  using Grid = std::array<float, kHeightScanDim>;
  static bool depression(const Grid& scan, double approach) noexcept {
    // Require a coherent stripe in the central 5 rows. One missing point cannot trigger it.
    for (int x = 2; x < 9 && x * 0.175 - 0.30 <= approach + 1e-6; ++x) {
      int low = 0;
      for (int y = 1; y <= 5; ++y) low += scan[y * 9 + x] < -0.28f;
      if (low >= 3) return true;
    }
    return false;
  }

  void reset() noexcept {
    last_.reset();
    lateral_ = elapsed_ = speed_ = integral_ = blend_ = hold_ = 0;
    estimate_ = {};
  }

  Command4D update(const G1LowState& state, const Command4D& demand, Command4D cmd,
                   double yaw, const Grid* scan) noexcept {
    // Never convert a commanded stop, crab walk, squat or turn into a forward stride.
    if (!(demand.vx >= 0.35f && demand.vx <= 1.05f && std::abs(demand.vy) < 1e-5f &&
          std::abs(demand.wz) < 1e-5f && demand.h_pelvis >= 0.65f && std::isfinite(yaw))) {
      reset();
      return cmd;
    }
    const auto stamp = state.timestamp_us;
    if (last_ && (stamp < *last_ || stamp - *last_ > 60000)) reset();
    if (!last_) speed_ = demand.vx;
    const double dt = last_ ? (stamp - *last_) * 1e-6 : 0.0;
    last_ = stamp;
    estimate_ = odom_.estimate(state);
    if (dt > 0 && estimate_.valid) {
      elapsed_ += dt;
      // Do not chase initial acceleration or individual steps.
      // At heel strike the lower foot may still be swinging. Limit innovation
      // so a short support ambiguity cannot dominate the low-pass estimate.
      if (elapsed_ > 0.5 && estimate_.clearance > 0.025) {
        speed_ += std::clamp(estimate_.vx - speed_, -0.15, 0.15) * dt / (0.18 + dt);
        if (blend_ == 0)
          integral_ = std::clamp(integral_ + dt * (demand.vx - speed_), -0.18, 0.12);
      }
      const double dy = std::sin(yaw) * estimate_.vx + std::cos(yaw) * estimate_.vy;
      lateral_ = std::clamp(lateral_ + dt * std::clamp(dy, -0.8, 0.8), -0.35, 0.35);
    }
    const bool detected = scan && cfg_.crossing_speed > 0 && depression(*scan, cfg_.approach);
    hold_ = detected ? 0.32 : std::max(0., hold_ - dt);
    blend_ = std::clamp(blend_ + dt * (hold_ > 0 ? 6.0 : -3.0), 0., 1.);
    const auto err = demand.vx - speed_;
    const double correction = std::clamp(cfg_.speed_gain * (err + integral_), -0.18, 0.12);
    cmd.vx = static_cast<float>((1 - blend_) * (demand.vx + correction) + blend_ * cfg_.crossing_speed);
    cmd.h_pelvis = static_cast<float>((1 - blend_) * demand.h_pelvis + blend_ * cfg_.crossing_height);
    cmd.vy = static_cast<float>(std::clamp(-cfg_.lateral_gain * lateral_, -0.16, 0.16));
    return cmd;
  }

  double speed() const noexcept { return speed_; }
  double lateral() const noexcept { return lateral_; }
  double blend() const noexcept { return blend_; }
  const G1Odometry::Estimate& estimate() const noexcept { return estimate_; }

 private:
  G1Odometry odom_;
  Config cfg_;
  G1Odometry::Estimate estimate_{};
  std::optional<uint64_t> last_;
  double elapsed_{}, lateral_{}, speed_{}, integral_{}, blend_{}, hold_{};
};

}  // namespace supermimic
