#pragma once

#include <array>
#include <iosfwd>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

#include "hardware_interface.hpp"
#include "drive_stress.hpp"
#include "servo_stress.hpp"

namespace supermimic {

struct G1ModelMeta {
  std::array<std::string, kNumJoints> joint_names{};
  std::array<float, kNumJoints> default_jpos{};
  std::array<float, kNumJoints> action_scale{};
  std::array<float, kNumJoints> kp{};
  std::array<float, kNumJoints> kd{};
};

struct MuJoCoTelemetry {
  double t{0.0};
  double x{0.0};
  double y{0.0};
  double z_pelvis{0.0};
  double z_stance{0.0};
  double trailing_ankle_x{0.0};
  double h_rel{0.0};
  double yaw{0.0};
  double vx_heading{0.0};
  double power_W{0.0};
  bool survived{true};
  // Post-step diagnostics only. Ankle-relative sole heights retain the legacy
  // fixed offset. Support x uses terrain contacts and is valid only in support.
  double left_ankle_x{}, left_sole_z{}, right_ankle_x{}, right_sole_z{};
  double left_support_x{}, left_support_fz{}, right_support_x{}, right_support_fz{};
  bool left_support{}, left_pit{}, left_wall{};
  bool right_support{}, right_pit{}, right_wall{};
  double pelvis_tilt_deg{}, torso_tilt_deg{};
  bool fail_height{}, fail_tilt{}, fail_drop{};
};

/**
 * @brief Zero-Python 500Hz C-MuJoCo backend implementing `G1HardwareInterface`.
 *
 * Directly links `libmujoco.so` to execute 500Hz physics stepping (`mj_step`) and
 * exact yaw-aligned 9x7 terrain height-scan raycasting (`mj_ray`, terrain group 0 only).
 */
class MuJoCoBackend final : public G1HardwareInterface {
 public:
  MuJoCoBackend(const std::string& model_path, const G1ModelMeta& meta);
  ~MuJoCoBackend() override;

  MuJoCoBackend(const MuJoCoBackend&) = delete;
  MuJoCoBackend& operator=(const MuJoCoBackend&) = delete;

  void reset();
  // Optional first-order torque response after saturation. Zero disables it.
  void set_motor_tau_ms(double tau_ms);
  void set_drive_profile(const std::string& profile) { drive_.configure(profile); }
  void write_drive_report(std::ostream& out) const { drive_.write_report(out); }

  bool read_state(G1LowState& state_out,
                  std::array<float, kHeightScanDim>* scan_out = nullptr) override;
  void write_command(const G1LowCmd& cmd) override;
  void write_command(const G1LowCmd& cmd, ServoStress<kNumJoints>* stress);
  void step_physics() override;
  double sim_time_s() const override { return d_ ? d_->time : 0.0; }
  std::string backend_name() const override { return "C-MuJoCo(500Hz)"; }

  G1RealtimeController::Config config() const;
  int saturated_joints() const noexcept { return saturated_joints_; }
  double peak_demand_ratio() const noexcept { return peak_demand_ratio_; }

  void compute_height_scan(std::array<float, kHeightScanDim>& out,
                           std::array<bool, kHeightScanDim>* valid = nullptr) const;
  MuJoCoTelemetry read_telemetry() const;
  // One headerless little-endian float64 row: time (seconds), then all 36 qpos.
  void write_pose(std::ostream& out) const;

  static G1ModelMeta load_meta_file(const std::string& path);

 private:
  mjModel* m_{nullptr};
  mjData* d_{nullptr};
  G1ModelMeta meta_;
  std::array<float, kNumJoints> limits_{};
  int saturated_joints_{0};
  double peak_demand_ratio_{0};
  double motor_alpha_{1.0};
  DriveStress<kNumJoints> drive_;

  std::array<int, kNumJoints> qpos_idx_{};
  std::array<int, kNumJoints> qvel_idx_{};
  std::array<int, kNumJoints> ctrl_idx_{};
  int pelvis_id_{-1};
  int torso_id_{-1};
  std::array<int, 3> gap_decks_{{-1, -1, -1}};
  int la_id_{-1};
  int ra_id_{-1};
  int imu_adr_{0};
};

}  // namespace supermimic
