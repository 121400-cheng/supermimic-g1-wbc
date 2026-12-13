#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <ostream>
#include <stdexcept>
#include <string>

namespace supermimic {

// Dimensionless, deliberately accelerated stress hypotheses for SIL. No
// measured motor constants. Each invocation represents one 2 ms joint tick.
template <std::size_t N>
class DriveStress {
 public:
  void configure(const std::string& name) {
    if (name != "nominal" && name != "speed" && name != "deadzone" &&
        name != "friction" && name != "thermal" && name != "combined")
      throw std::invalid_argument("Unknown drive profile: " + name);
    name_ = name;
    speed_ = name == "speed" || name == "combined";
    deadzone_ = name == "deadzone" || name == "combined";
    friction_ = name == "friction" || name == "combined";
    thermal_ = name == "thermal" || name == "combined";
    reset();
  }

  void reset() {
    load_.fill(0);
    stats_ = {};
  }

  // Input already clipped to the actuator's static torque range. Losses act
  // on the target once. Re-applying them to filter memory would compound drag.
  double apply(std::size_t joint, double target, double velocity, double limit,
               double previous, double alpha) {
    ++stats_.samples;
    if (deadzone_ && target != 0) {
      const double residual = std::max(0.0, std::abs(target) - 0.005 * limit);
      stats_.zeroed += residual == 0;
      target = std::copysign(residual, target);
    }
    if (friction_ && target * velocity > 0) {
      // Residual drive loss during motoring only. No extra passive joint
      // friction, braking torque, or changes to MuJoCo contact parameters.
      const double loss = 0.015 * limit * std::tanh(std::abs(velocity) / 0.4);
      target = std::copysign(std::max(0.0, std::abs(target) - loss), target);
      ++stats_.loss;
    }
    double applied = alpha == 1.0 ? target : previous + alpha * (target - previous);
    // Use the filtered torque's sign for motoring vs braking. A fall in the
    // available torque envelope must also constrain the filter's memory.
    double speed_scale = 1, thermal_scale = 1;
    if (speed_ && applied * velocity > 0) {
      speed_scale -= 0.55 * std::clamp((std::abs(velocity) - 4.0) / 12.0, 0.0, 1.0);
      stats_.min_speed = std::min(stats_.min_speed, speed_scale);
      stats_.speed_active += speed_scale < 1;
      stats_.speed_hits += speed_scale < 1 && std::abs(applied) > limit * speed_scale;
    }
    if (thermal_) {
      thermal_scale -= 0.45 * std::clamp((load_[joint] - 0.025) / 0.095, 0.0, 1.0);
      stats_.min_thermal = std::min(stats_.min_thermal, thermal_scale);
      stats_.thermal_active += thermal_scale < 1;
      stats_.thermal_hits += thermal_scale < 1 && std::abs(applied) > limit * thermal_scale;
    }
    if (speed_scale < 1 || thermal_scale < 1) {
      const double cap = limit * std::min(speed_scale, thermal_scale);
      stats_.clipped += std::abs(applied) > cap;
      applied = std::clamp(applied, -cap, cap);
    }
    if (thermal_) {
      const double effort = applied / limit;
      load_[joint] += heat_alpha_ * (effort * effort - load_[joint]);
      stats_.peak_load = std::max(stats_.peak_load, load_[joint]);
    }
    stats_.peak_output = std::max(stats_.peak_output, std::abs(applied) / limit);
    return applied;
  }

  void write_report(std::ostream& out) const {
    out.precision(17);
    out << "{\"schema\":1,\"profile\":\"" << name_ << "\",\"joint_ticks\":" << stats_.samples
        << ",\"deadzone_zeroed\":" << stats_.zeroed << ",\"friction_active\":" << stats_.loss
        << ",\"speed_active\":" << stats_.speed_active << ",\"speed_clipped\":" << stats_.speed_hits
        << ",\"thermal_active\":" << stats_.thermal_active << ",\"thermal_clipped\":" << stats_.thermal_hits
        << ",\"dynamic_clipped\":" << stats_.clipped
        << ",\"min_speed_scale\":" << stats_.min_speed << ",\"min_thermal_scale\":" << stats_.min_thermal
        << ",\"peak_load_proxy\":" << stats_.peak_load << ",\"peak_output_ratio\":" << stats_.peak_output
        << "}\n";
  }

 private:
  std::string name_ = "nominal";
  bool speed_{}, deadzone_{}, friction_{}, thermal_{};
  const double heat_alpha_ = -std::expm1(-0.002 / 0.5);
  std::array<double, N> load_{};
  struct Stats {
    std::uint64_t samples{}, zeroed{}, loss{}, speed_active{}, speed_hits{},
                  thermal_active{}, thermal_hits{}, clipped{};
    double peak_output{}, peak_load{}, min_speed{1}, min_thermal{1};
  } stats_;
};

}  // namespace supermimic
