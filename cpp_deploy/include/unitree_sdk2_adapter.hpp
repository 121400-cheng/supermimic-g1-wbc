#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "hardware_interface.hpp"
#include "unitree_hg_layout.hpp"

namespace unitree_hg::msg::dds_ {
class LowState_;
class LowCmd_;
}

namespace supermimic {

// Offline, single-threaded G1 29-DoF PR-mode log adapter. No channel or SDK runtime.
class UnitreeSdk2Adapter final : public G1HardwareInterface {
 public:
  using JointNames = std::array<std::string, kNumJoints>;
  using LowCmdWire = hg::LowCmd;
  using MotorCmdWire = hg::MotorCmd;

  // PR joint indices from Unitree's G1 ankle example. Slots 29..34 are unused.
  static JointNames sdk_order() {
    return {"left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
            "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint",
            "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
            "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint",
            "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
            "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
            "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"};
  }

  explicit UnitreeSdk2Adapter(const JointNames& policy_names) {
    const auto sdk = sdk_order();
    std::array<bool, kNumJoints> used{};
    for (int j = 0; j < kNumJoints; ++j) {
      const auto it = std::find(sdk.begin(), sdk.end(), policy_names[j]);
      const auto index = static_cast<std::size_t>(it - sdk.begin());
      if (it == sdk.end() || used[index])
        throw std::invalid_argument("Unknown or duplicate G1 joint: " + policy_names[j]);
      used[index] = true;
      sdk_index_[j] = index;
    }
  }

  // Backwards-compatible local mock. The label is never interpreted as a network interface.
  explicit UnitreeSdk2Adapter(std::string label = "offline") : UnitreeSdk2Adapter(sdk_order()) {
    mock_ = true;
    label_ = std::move(label);
  }

  // Replay timestamps are supplied by the recording in controller clock units.
  // The HG uint32 tick is used only for ordering, with modular wraparound.
  bool ingest(std::span<const std::byte> image, uint64_t sample_us) noexcept {
    hg::LowState msg{};
    available_ = false;
    encoded_ = false;
    if (!hg::unpack(image, msg) || msg.mode_pr != 0) return false;
    if (seen_) {
      const uint32_t delta = msg.tick - tick_;
      if (!delta || delta >= 0x80000000u || sample_us <= state_.timestamp_us ||
          machine_ != msg.mode_machine) return false;
    }
    G1LowState next{};
    next.timestamp_us = sample_us;
    const auto& imu = msg.imu_state;
    const double w = imu.quaternion[0], x = imu.quaternion[1], y = imu.quaternion[2], z = imu.quaternion[3];
    const double norm2 = w*w + x*x + y*y + z*z;
    if (!std::isfinite(norm2) || std::abs(norm2 - 1.0) > 0.1) return false;
    next.projected_gravity = {static_cast<float>(2*(w*y - x*z)/norm2),
                              static_cast<float>(-2*(w*x + y*z)/norm2),
                              static_cast<float>(1 - 2*(w*w + z*z)/norm2)};
    next.imu_ang_vel = imu.gyroscope;
    for (float v : next.imu_ang_vel) if (!std::isfinite(v)) return false;
    for (int j = 0; j < kNumJoints; ++j) {
      const auto& m = msg.motor_state[sdk_index_[j]];
      if (!std::isfinite(m.q) || !std::isfinite(m.dq) || m.motorstate) return false;
      next.q[j] = m.q;
      next.dq[j] = m.dq;
    }
    state_ = next;
    machine_ = msg.mode_machine;
    tick_ = msg.tick;
    seen_ = available_ = true;
    return true;
  }

  // Accept a reference to the generated unitree_hg::msg::dds_::LowState_.
  // The SDK's own CRC is defined over its local object representation.
  template <class State>
  bool ingest_generated(const State& msg, uint64_t sample_us) noexcept {
    static_assert(std::is_same_v<State, unitree_hg::msg::dds_::LowState_>);
    static_assert(std::is_trivially_copyable_v<State> && sizeof(State) == sizeof(hg::LowState));
    return ingest(std::as_bytes(std::span(&msg, 1)), sample_us);
  }

  bool read_state(G1LowState& out, std::array<float, kHeightScanDim>* scan = nullptr) override {
    if (!available_ || scan) return false;  // HG LowState has no range image.
    out = state_;
    return true;
  }

  void write_command(const G1LowCmd& cmd) override {
    encoded_ = false;
    if (!available_ && !mock_) throw std::logic_error("No validated HG state for mode_machine");
    hg::LowCmd packed{};
    packed.mode_pr = 0;
    packed.mode_machine = machine_;
    for (int j = 0; j < kNumJoints; ++j) {
      auto& m = packed.motor_cmd[sdk_index_[j]];
      if (!std::isfinite(cmd.kd[j]) || cmd.kd[j] < 0) throw std::invalid_argument("Invalid HG damping");
      m.kd = cmd.kd[j];
      if (cmd.estop_active) {
        // HG has no estop field. Distinguish a damping target from a disabled slot.
        m.mode = m.kd > 0 ? 1 : 0;
        continue;
      }
      m.mode = 1;
      m.q = cmd.q_des[j];
      m.dq = cmd.dq_des[j];
      m.kp = cmd.kp[j];
      m.tau = cmd.tau_ff[j];  // tau_total is diagnostic, never feedforward.
      if (!std::isfinite(m.q) || !std::isfinite(m.dq) || !std::isfinite(m.tau) ||
          !std::isfinite(m.kp) || m.kp < 0) throw std::invalid_argument("Invalid HG motor command");
    }
    packed.crc = hg::crc32(packed);
    command_ = packed;
    encoded_ = true;
  }

  const LowCmdWire& last_wire_cmd() const {
    if (!encoded_) throw std::logic_error("No valid HG command image");
    return command_;
  }

  hg::Image<hg::LowCmd> command_image() const {
    return std::bit_cast<hg::Image<hg::LowCmd>>(last_wire_cmd());
  }

  template <class Cmd>
  void copy_to_generated(Cmd& msg) const {
    static_assert(std::is_same_v<Cmd, unitree_hg::msg::dds_::LowCmd_>);
    static_assert(std::is_trivially_copyable_v<Cmd> && sizeof(Cmd) == sizeof(hg::LowCmd));
    std::memcpy(static_cast<void*>(&msg), &last_wire_cmd(), sizeof(msg));
  }

  void inject_state(const G1LowState& s) {
    if (!mock_) throw std::logic_error("Raw injection requires the mock constructor");
    state_ = s;
    available_ = true;
    encoded_ = false;
  }

  void step_physics() override { if (mock_) mock_time_s_ += 0.002; }
  double sim_time_s() const override { return mock_ ? mock_time_s_ : state_.timestamp_us * 1e-6; }
  std::string backend_name() const override { return mock_ ? "HG-mock(" + label_ + ")" : "HG-offline"; }

 private:
  std::array<std::size_t, kNumJoints> sdk_index_{};
  G1LowState state_{};
  hg::LowCmd command_{};
  uint32_t tick_{};
  uint8_t machine_{};
  bool available_{false}, seen_{false}, encoded_{false}, mock_{false};
  std::string label_;
  double mock_time_s_{0};
};

}  // namespace supermimic
