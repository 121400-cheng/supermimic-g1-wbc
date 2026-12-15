#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#include "g1_realtime_controller.hpp"

namespace supermimic {

// G1 29-DoF leg geometry in metres from the mjlab G1 kinematic tree. Both
// feet have capsule soles. Use the endpoints of the central capsule and the
// lowest endpoint on each foot as a rolling contact proxy.
class G1Odometry {
 public:
  struct Vec {
    double x{}, y{}, z{};
    Vec operator+(Vec b) const { return {x+b.x, y+b.y, z+b.z}; }
    Vec operator*(double a) const { return {x*a, y*a, z*a}; }
    double dot(Vec b) const { return x*b.x + y*b.y + z*b.z; }
    Vec cross(Vec b) const { return {y*b.z - z*b.y, z*b.x - x*b.z, x*b.y - y*b.x}; }
    double norm() const { return std::sqrt(dot(*this)); }
  };

  struct Estimate {
    double vx{}, vy{}, height{}, left_weight{}, clearance{};
    bool valid{};
  };

  explicit G1Odometry(const std::array<std::string, kNumJoints>& names) {
    constexpr const char* part[6] = {"hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"};
    for (int i = 0; i < 12; ++i) {
      const auto name = std::string(i < 6 ? "left_" : "right_") + part[i % 6] + "_joint";
      const auto p = std::find(names.begin(), names.end(), name);
      if (p == names.end()) throw std::invalid_argument("Missing leg joint: " + name);
      indices_[i] = static_cast<int>(p - names.begin());
    }
  }

  Estimate estimate(const G1LowState& s) const noexcept {
    const auto& g = s.projected_gravity;
    const Vec up{-g[0], -g[1], -g[2]};
    const double horiz = std::hypot(g[1], g[2]);
    if (!(horiz > 0.5 && up.z > 0.5 && std::abs(up.norm() - 1) < 0.05)) return {};
    const Vec side{0, up.z / horiz, -up.y / horiz};
    const Vec forward = side.cross(up);
    const auto left = foot(s, up, 0);
    const auto right = foot(s, up, 6);
    // Soft support switching avoids discontinuities when both feet touch.
    const double w = std::clamp(0.5 + (left.depth - right.depth) / 0.016, 0., 1.);
    const Vec v = left.velocity * w + right.velocity * (1 - w);
    const double height = std::max(left.depth, right.depth);
    if (!(height > 0.40 && height < 0.88 && v.norm() < 3.0)) return {};
    return {v.dot(forward), v.dot(side), height, w, std::abs(left.ankle - right.ankle), true};
  }

  // Rolling contact positions relative to the pelvis in the local horizontal frame.
  // Call only for states that passed estimate(). No simulator pose is required.
  std::array<Vec, 2> contact_positions(const G1LowState& s) const noexcept {
    const auto& g = s.projected_gravity;
    const Vec up{-g[0], -g[1], -g[2]};
    const double h = std::hypot(g[1], g[2]);
    if (!(h > .5 && up.z > .5 && std::abs(up.norm()-1) < .05)) return {};
    const Vec side{0, up.z/h, -up.y/h}, forward = side.cross(up);
    std::array<Vec, 2> result{};
    for (int i = 0; i < 2; ++i) {
      const auto p = foot(s, up, 6*i).position;
      result[i] = {p.dot(forward), p.dot(side), p.dot(up) - .010};
    }
    return result;
  }

 private:
  struct Frame {
    Vec x{1,0,0}, y{0,1,0}, z{0,0,1}, pos{}, vel{}, omega{};
    void shift(double dx, double dy, double dz) {
      const auto r = x*dx + y*dy + z*dz;
      pos = pos + r;
      vel = vel + omega.cross(r);
    }
    void rotate(Vec& u, Vec& v, Vec axis, double angle, double rate) {
      const double c = std::cos(angle), s = std::sin(angle);
      const auto old = u;
      u = old*c + v*s;
      v = v*c + old*(-s);
      omega = omega + axis*rate;
    }
  };
  struct Foot {
    double depth, ankle;
    Vec velocity, position;
  };

  Foot foot(const G1LowState& s, Vec up, int start) const noexcept {
    const double sign = (start == 0) ? 1.0 : -1.0;
    const auto* j = indices_.data() + start;
    Frame f;
    f.omega = {s.imu_ang_vel[0], s.imu_ang_vel[1], s.imu_ang_vel[2]};
    f.shift(0, sign*0.064452, -0.1027);
    f.rotate(f.z, f.x, f.y, s.q[j[0]], s.dq[j[0]]);
    f.shift(0, sign*0.052, -0.030465);
    constexpr double mounting = 0.1749;  // half-angle quaternion y = 0.08733857
    f.rotate(f.z, f.x, f.y, -mounting, 0);
    f.rotate(f.y, f.z, f.x, s.q[j[1]], s.dq[j[1]]);
    f.shift(0.025001, 0, -0.12412);
    f.rotate(f.x, f.y, f.z, s.q[j[2]], s.dq[j[2]]);
    f.shift(-0.078273, sign*0.0021489, -0.17734);
    f.rotate(f.z, f.x, f.y, mounting + s.q[j[3]], s.dq[j[3]]);
    f.shift(0, -sign*0.000094445, -0.30001);
    f.rotate(f.z, f.x, f.y, s.q[j[4]], s.dq[j[4]]);
    f.shift(0, 0, -0.017558);
    f.rotate(f.y, f.z, f.x, s.q[j[5]], s.dq[j[5]]);
    const double ankle = -f.pos.dot(up);
    f.shift(0.039 - 0.093 * std::clamp(f.x.dot(up) / 0.025, -1., 1.), 0, -0.025);
    // Stationary contact assumption. No base velocity, foot forces or contact labels are inputs.
    return {0.010 - f.pos.dot(up), ankle, (f.vel + f.omega.cross(up * -0.010)) * -1, f.pos};
  }
  std::array<int, 12> indices_{};
};

}  // namespace supermimic
