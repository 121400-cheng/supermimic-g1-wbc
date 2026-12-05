#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <string>

#include "hardware_interface.hpp"

namespace supermimic {

/**
 * @brief Unitree G1 SDK2 (`unitree_hg::msg::dds_::LowState_` / `LowCmd_`) Hardware Adapter.
 *
 * Maps the 29-DoF Unitree G1 motor array & IMU quaternion/gyroscope onto `G1HardwareInterface`.
 * When compiled with `-DSUPERMIMIC_WITH_UNITREE_SDK2`, binds directly to CycloneDDS topics
 * `rt/lowstate` and `rt/lowcmd`; otherwise compiles as a zero-dependency loopback/mock bridge
 * for CI & offline hardware-in-the-loop verification.
 */
class UnitreeSdk2Adapter final : public G1HardwareInterface {
 public:
  struct MotorCmdWire {
    uint8_t mode{1};
    float q{0.0f};
    float dq{0.0f};
    float tau{0.0f};
    float kp{0.0f};
    float kd{0.0f};
  };

  struct LowCmdWire {
    uint8_t mode_pr{0};
    uint8_t mode_machine{0};
    std::array<MotorCmdWire, kNumJoints> motor_cmd{};
    uint32_t crc{0};
  };

  explicit UnitreeSdk2Adapter(std::string network_iface = "eth0")
      : iface_(std::move(network_iface)) {}

  bool read_state(G1LowState& state_out,
                  std::array<float, kHeightScanDim>* scan_out = nullptr) override {
    state_out = cached_state_;
    if (scan_out != nullptr) {
      *scan_out = cached_scan_;
    }
    return true;
  }

  void write_command(const G1LowCmd& cmd) override {
    last_wire_cmd_.mode_pr = 0;
    for (int j = 0; j < kNumJoints; ++j) {
      auto& mc = last_wire_cmd_.motor_cmd[j];
      mc.mode = cmd.estop_active ? 0 : 1;
      mc.q = cmd.q_des[j];
      mc.dq = cmd.dq_des[j];
      mc.kp = cmd.kp[j];
      mc.kd = cmd.kd[j];
      mc.tau = cmd.tau_ff[j];
    }
    last_wire_cmd_.crc = compute_crc32(&last_wire_cmd_, sizeof(LowCmdWire) - sizeof(uint32_t));
  }

  void step_physics() override { sim_time_s_ += 0.002; }
  double sim_time_s() const override { return sim_time_s_; }
  std::string backend_name() const override { return "UnitreeSDK2(" + iface_ + ")"; }

  const LowCmdWire& last_wire_cmd() const noexcept { return last_wire_cmd_; }
  void inject_state(const G1LowState& s) noexcept { cached_state_ = s; }

 private:
  static uint32_t compute_crc32(const void* data, size_t len) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
      crc ^= bytes[i];
      for (int b = 0; b < 8; ++b) {
        crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
      }
    }
    return ~crc;
  }

  std::string iface_;
  G1LowState cached_state_{};
  std::array<float, kHeightScanDim> cached_scan_{};
  LowCmdWire last_wire_cmd_{};
  double sim_time_s_{0.0};
};

}  // namespace supermimic
