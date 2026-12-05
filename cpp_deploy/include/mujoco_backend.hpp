#pragma once

#include <array>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

#include "hardware_interface.hpp"

namespace supermimic {

struct G1ModelMeta {
  std::array<std::string, kNumJoints> joint_names{};
  std::array<float, kNumJoints> default_jpos{};
  std::array<float, kNumJoints> action_scale{};
};

struct MuJoCoTelemetry {
  double t{0.0};
  double x{0.0};
  double y{0.0};
  double z_pelvis{0.0};
  double z_stance{0.0};
  double h_rel{0.0};
  double yaw{0.0};
  double vx_heading{0.0};
  double power_W{0.0};
  bool survived{true};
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

  bool read_state(G1LowState& state_out,
                  std::array<float, kHeightScanDim>* scan_out = nullptr) override;
  void write_command(const G1LowCmd& cmd) override;
  void step_physics() override;
  double sim_time_s() const override { return d_ ? d_->time : 0.0; }
  std::string backend_name() const override { return "C-MuJoCo(500Hz)"; }

  // Direct position-actuator write matching MuJoCo G1 position servo model
  void write_position_targets(const std::array<float, kNumJoints>& q_des);

  void compute_height_scan(std::array<float, kHeightScanDim>& out) const;
  MuJoCoTelemetry read_telemetry() const;

  static G1ModelMeta load_meta_file(const std::string& path);

 private:
  mjModel* m_{nullptr};
  mjData* d_{nullptr};
  G1ModelMeta meta_;

  std::array<int, kNumJoints> qpos_idx_{};
  std::array<int, kNumJoints> qvel_idx_{};
  std::array<int, kNumJoints> ctrl_idx_{};
  int pelvis_id_{-1};
  int la_id_{-1};
  int ra_id_{-1};
  int imu_adr_{0};
};

}  // namespace supermimic
