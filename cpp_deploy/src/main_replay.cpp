// Offline 500 Hz sensor replay driven by verify_replay.py. No hardware or wall clock.
#include "g1_realtime_controller.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>

using namespace supermimic;

namespace {
// Wire fields are little-endian scalars and arrays, never padded C++ structs.
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

template <class T>
void read_field(std::istream& in, T& value) {
  in.read(reinterpret_cast<char*>(&value), sizeof(value));
}

template <class T>
void write_field(std::ostream& out, const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void check_command(const G1LowCmd& cmd, float damping) {
  for (const auto* field : {&cmd.q_des, &cmd.dq_des, &cmd.kp, &cmd.kd, &cmd.tau_ff, &cmd.tau_total}) {
    if (!std::all_of(field->begin(), field->end(), [](float x) { return std::isfinite(x); })) {
      throw std::runtime_error("Non-finite actuator command");
    }
  }
  if (cmd.estop_active) {
    for (int j = 0; j < kNumJoints; ++j) {
      if (cmd.kp[j] != 0 || cmd.kd[j] != damping || cmd.dq_des[j] != 0 || cmd.tau_ff[j] != 0) {
        throw std::runtime_error("Unexpected command while damping is latched");
      }
    }
  }
}

void replay_episode(std::istream& in, std::ostream& out, OnnxPolicyRunner& runner,
                    const G1RealtimeController::Config& config) {
  uint32_t frames{};
  read_field(in, frames);
  if (frames == 0) throw std::runtime_error("Empty replay episode");
  G1RealtimeController controller(runner, config);
  G1LowState state;
  Command4D command;
  std::array<float, kHeightScanDim> scan{};
  std::array<float, kPerceptiveInputDim> obs{};
  for (uint32_t tick = 0; tick < frames; ++tick) {
    uint64_t now_us{};
    read_field(in, state.timestamp_us);
    read_field(in, now_us);
    read_field(in, state.projected_gravity);
    read_field(in, state.imu_ang_vel);
    read_field(in, state.q);
    read_field(in, state.dq);
    read_field(in, command.vx);
    read_field(in, command.vy);
    read_field(in, command.wz);
    read_field(in, command.h_pelvis);
    std::optional<uint64_t> scan_stamp;
    if (runner.is_perceptive()) {
      read_field(in, scan);
      uint64_t stamp{};
      read_field(in, stamp);
      // A trace without a scanner clock must not claim to verify scanner freshness.
      if (stamp != std::numeric_limits<uint64_t>::max()) scan_stamp = stamp;
    }
    const auto* heights = runner.is_perceptive() ? &scan : nullptr;

    if (tick == 0) controller.reset(state);
    const auto result = controller.step_sim_500hz(state, command, heights, now_us, scan_stamp);
    check_command(result, config.kd_estop);
    write_field(out, controller.policy_ticks());
    write_field(out, static_cast<uint32_t>(result.estop_active));
    write_field(out, controller.last_action());
    write_field(out, result.q_des);
    if (tick % 10 == 0 && !result.estop_active) {
      controller.pack_observation(state, command, heights, obs.data());
      out.write(reinterpret_cast<const char*>(obs.data()), runner.input_dim() * sizeof(float));
    }
  }
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 4) {
    std::cerr << "Usage: g1_replay <policy.onnx> <frames.bin> <outputs.bin>\n";
    return 2;
  }
  OnnxPolicyRunner runner(argv[1], 1);
  std::ifstream in(argv[2], std::ios::binary);
  std::ofstream out(argv[3], std::ios::binary);
  in.exceptions(std::ios::badbit | std::ios::failbit);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  uint32_t magic{}, dim{}, episodes{};
  read_field(in, magic);
  read_field(in, dim);
  read_field(in, episodes);
  if (magic != 0x32523147u || dim != static_cast<uint32_t>(runner.input_dim()) || !episodes) {
    throw std::runtime_error("Invalid G1R2 header or model dimension");
  }
  G1RealtimeController::Config config{};
  read_field(in, config.default_q);
  read_field(in, config.action_scale);
  read_field(in, config.kp);
  read_field(in, config.kd);
  // This replay tests position targets. The models do not encode torque limits.
  config.torque_limit.fill(std::numeric_limits<float>::max());
  for (uint32_t i = 0; i < episodes; ++i) replay_episode(in, out, runner, config);
  if (in.peek() != std::istream::traits_type::eof()) throw std::runtime_error("Trailing input data");
  out.close();
  std::cout << runner.ort_version() << '\n';
  return 0;
} catch (const std::exception& ex) {
  std::cerr << "Replay failed: " << ex.what() << '\n';
  return 1;
}
