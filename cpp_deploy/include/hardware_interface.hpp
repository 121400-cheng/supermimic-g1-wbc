#pragma once

#include <array>
#include <string>

#include "g1_realtime_controller.hpp"

namespace supermimic {

/**
 * @brief Hardware Abstraction Layer (HAL) decoupling `G1RealtimeController` from backend.
 *
 * The exact same C++20 500Hz PD / 50Hz ONNX controller runs unmodified on:
 *  - `MuJoCoBackend` (zero-Python 500Hz C-MuJoCo closed-loop Sim2Sim)
 *  - `UnitreeSdk2Adapter` (Unitree G1 DDS `rt/lowstate` / `rt/lowcmd` hardware bridge)
 */
class G1HardwareInterface {
 public:
  virtual ~G1HardwareInterface() = default;

  virtual bool read_state(G1LowState& state_out,
                          std::array<float, kHeightScanDim>* scan_out = nullptr) = 0;
  virtual void write_command(const G1LowCmd& cmd) = 0;
  virtual void step_physics() = 0;
  virtual double sim_time_s() const = 0;
  virtual std::string backend_name() const = 0;
};

}  // namespace supermimic
