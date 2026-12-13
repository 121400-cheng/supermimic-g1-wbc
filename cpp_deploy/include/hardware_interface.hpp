#pragma once

#include <array>
#include <string>

#include "g1_realtime_controller.hpp"

namespace supermimic {

/**
 * @brief Controller interface for simulation and offline tests.
 *
 * MuJoCoBackend advances a simulated robot. UnitreeSdk2Adapter is an in-memory
 * mock. Neither backend communicates with physical hardware.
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
