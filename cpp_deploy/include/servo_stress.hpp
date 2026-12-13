#pragma once

// Simulation-only perturbations. The play operator acts on the received
// position reference. The passive torque is independent of the motor filter.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <stdexcept>

namespace supermimic {

template <std::size_t N>
class ServoStress {
 public:
  struct Output { double reference, passive_nm; };
  struct Stats {
    std::uint64_t samples{}, bypass{}, play_offset{}, play_held{}, friction_active{};
    double peak_offset_rad{}, peak_friction_nm{}, dissipation_j{};
  };

  ServoStress(double half_width_mrad, double passive_fraction, const std::array<float, N>& initial)
      : width_(half_width_mrad * .001), fraction_(passive_fraction) {
    if (!std::isfinite(half_width_mrad) || half_width_mrad < 0 || half_width_mrad > 20 ||
        !std::isfinite(fraction_) || fraction_ < 0 || fraction_ > .05)
      throw std::invalid_argument("Expected play half-width 0..20 mrad and passive friction fraction 0..0.05");
    reset(initial);
  }

  void reset(const std::array<float, N>& initial) {
    for (std::size_t i = 0; i < N; ++i) {
      if (!std::isfinite(initial[i])) throw std::invalid_argument("Invalid initial reference");
      previous_[i] = target_[i] = initial[i];
    }
    stats_ = {};
  }

  Output apply(std::size_t i, double command, double velocity, double limit, bool damping) {
    if (i >= N || !std::isfinite(command) || !std::isfinite(velocity) ||
        !std::isfinite(limit) || limit <= 0) throw std::invalid_argument("Invalid servo input");
    ++stats_.samples;
    if (damping) {
      ++stats_.bypass;
      return {command, 0};
    }
    const double old = target_[i];
    const double q = width_ == 0 ? command : std::clamp(old, command - width_, command + width_);
    const double offset = std::abs(q - command);
    stats_.play_held += command != previous_[i] && q == old;
    stats_.play_offset += offset > 0;
    stats_.peak_offset_rad = std::max(stats_.peak_offset_rad, offset);
    previous_[i] = command;
    target_[i] = q;
    const double passive = fraction_ == 0 ? 0 : -fraction_ * limit * std::tanh(velocity / smoothing_rad_s);
    stats_.friction_active += std::abs(passive) > 1e-9;
    stats_.peak_friction_nm = std::max(stats_.peak_friction_nm, std::abs(passive));
    stats_.dissipation_j -= passive * velocity * .002;  // pre-integration power times one 2 ms step
    return {q, passive};
  }

  const Stats& stats() const noexcept { return stats_; }
  void report(std::ostream& out) const {
    out.precision(17);
    out << "{\"half_width_mrad\":" << width_*1000 << ",\"passive_fraction\":" << fraction_
        << ",\"smoothing_rad_s\":" << smoothing_rad_s << ",\"joint_ticks\":" << stats_.samples
        << ",\"bypass\":" << stats_.bypass << ",\"play_offset\":" << stats_.play_offset
        << ",\"play_held\":" << stats_.play_held << ",\"friction_active\":" << stats_.friction_active
        << ",\"peak_offset_rad\":" << stats_.peak_offset_rad
        << ",\"peak_friction_nm\":" << stats_.peak_friction_nm
        << ",\"dissipation_j\":" << stats_.dissipation_j << "}\n";
  }

 private:
  static constexpr double smoothing_rad_s = .2;
  double width_, fraction_;
  std::array<double, N> previous_{}, target_{};
  Stats stats_{};
};

}  // namespace supermimic
