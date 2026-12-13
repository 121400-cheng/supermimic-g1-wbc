// In-process test only. reference.hpp contains the pinned SDK's generated
// value types, joint order and CRC function, with DDS registration excluded.
#include "unitree_sdk2_adapter.hpp"
#include "mujoco_backend.hpp"
#include "reference.hpp"

#include <iostream>
#include <sstream>

using namespace supermimic;
using unitree_hg::msg::dds_::LowCmd_;
using unitree_hg::msg::dds_::LowState_;

namespace {
#define CHECK(x) do { if (!(x)) throw std::runtime_error("Failed: " #x); } while (false)
constexpr uint8_t fixture_machine = 17;  // Arbitrary, not a device identifier.
constexpr int count = 500;
using Indices = std::array<std::size_t, kNumJoints>;

template<class T>
uint32_t official_crc(const T& message) {
  std::array<uint32_t, sizeof(T) / 4> words{};
  std::memcpy(words.data(), &message, sizeof(message));
  return Crc32Core(words.data(), words.size() - 1);
}

std::string pose(const MuJoCoBackend& plant) {
  std::ostringstream out;
  plant.write_pose(out);
  return out.str();
}

// Simulated sensors. Only the quaternion is taken from the pose. Position,
// root velocity, contact and ground-truth headings never enter the controller.
void sample(LowState_& msg, const G1LowState& raw, const Indices& slots,
            const MuJoCoBackend& plant, uint32_t tick) {
  std::array<double, 4> quaternion{};
  const auto data = pose(plant);
  CHECK(data.size() == 37 * sizeof(double));
  std::memcpy(quaternion.data(), data.data() + 4 * sizeof(double), sizeof(quaternion));
  std::copy(quaternion.begin(), quaternion.end(), msg.imu_state().quaternion().begin());
  msg.imu_state().gyroscope() = raw.imu_ang_vel;
  msg.mode_machine() = fixture_machine;
  msg.tick() = tick;
  for (int j = 0; j < kNumJoints; ++j) {
    auto& motor = msg.motor_state()[slots[j]];
    motor.mode() = 1;
    motor.q() = raw.q[j];
    motor.dq() = raw.dq[j];
  }
  msg.crc() = official_crc(msg);
}

// Independent simulated receiver reads official accessors, not adapter fields.
G1LowCmd decode(const LowCmd_& msg, const Indices& slots) {
  CHECK(msg.crc() == official_crc(msg));
  CHECK(msg.mode_machine() == fixture_machine && msg.mode_pr() == 0);
  G1LowCmd result{};
  for (int j = 0; j < kNumJoints; ++j) {
    const auto& motor = msg.motor_cmd()[slots[j]];
    CHECK(motor.mode() == 1);
    result.q_des[j] = motor.q();
    result.dq_des[j] = motor.dq();
    result.tau_ff[j] = motor.tau();
    result.kp[j] = motor.kp();
    result.kd[j] = motor.kd();
  }
  for (std::size_t i = kNumJoints; i < msg.motor_cmd().size(); ++i)
    CHECK(msg.motor_cmd()[i] == unitree_hg::msg::dds_::MotorCmd_{});
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) throw std::invalid_argument("Expected scene.mjb policy.onnx meta.txt");
  const auto meta = MuJoCoBackend::load_meta_file(argv[3]);
  MuJoCoBackend direct(argv[1], meta), loop(argv[1], meta);
  OnnxPolicyRunner runner(argv[2], 1);
  const auto cfg = loop.config();
  G1RealtimeController ctrl(runner, cfg);
  UnitreeSdk2Adapter adapter(meta.joint_names);
  Indices slots{};
  for (int j = 0; j < kNumJoints; ++j) {
    const auto it = std::find(sdk_pr_names.begin(), sdk_pr_names.end(), meta.joint_names[j]);
    CHECK(it != sdk_pr_names.end());
    slots[j] = it - sdk_pr_names.begin();
  }
  G1LowState raw{}, state{};
  std::array<float, kHeightScanDim> terrain{};
  auto* scan = runner.is_perceptive() ? &terrain : nullptr;
  const Command4D demand{0.65f, 0, 0, 0.73f};
  float max_gravity_error = 0;
  int damping_frames = 0;
  for (int k = 0; k < count + 33; ++k) {
    const uint64_t now = 2000ull * k;
    CHECK(loop.read_state(raw, scan));
    CHECK(raw.timestamp_us == now);
    // After one second, hold the last accepted sample for 62 ms, then
    // restore delivery. The independent range sensor remains available.
    if (k < count || k >= count + 31) {
      LowState_ msg{};
      sample(msg, raw, slots, loop, 0xffffff00u + k);  // Exercise tick wrap.
      if (k == 10) {
        const auto q = msg.motor_state()[0].q();
        msg.motor_state()[0].q() += 1.0f;
        CHECK(!adapter.ingest_generated(msg, now) && !adapter.read_state(state));
        msg.motor_state()[0].q() = q;
      }
      CHECK(adapter.ingest_generated(msg, now) && adapter.read_state(state));
      CHECK(state.timestamp_us == now && state.q == raw.q && state.dq == raw.dq);
      CHECK(state.imu_ang_vel == raw.imu_ang_vel);
      for (int i = 0; i < 3; ++i) {
        const float delta = std::abs(raw.projected_gravity[i] - state.projected_gravity[i]);
        CHECK(delta <= 2e-7f);
        max_gravity_error = std::max(max_gravity_error, delta);
      }
    }
    if (k == 0) ctrl.reset(state);
    const auto out = ctrl.step_sim_500hz(state, demand, scan, now, now);
    const bool stop = k >= count + 30;  // Last acquisition at count - 1.
    CHECK(out.estop_active == stop);
    if (!stop) CHECK(out.policy_seq == static_cast<uint64_t>(k / 10 + 1));
    adapter.write_command(out);
    LowCmd_ encoded{};
    adapter.copy_to_generated(encoded);
    const auto received = decode(encoded, slots);
    CHECK(received.kp == out.kp && received.kd == out.kd);
    CHECK(received.dq_des == out.dq_des && received.tau_ff == out.tau_ff);
    if (!stop) {
      CHECK(received.q_des == out.q_des);
    } else {
      ++damping_frames;
      for (int i = 0; i < kNumJoints; ++i)
        CHECK(received.q_des[i] == 0 && received.kp[i] == 0 && received.kd[i] == cfg.kd_estop &&
              received.dq_des[i] == 0 && received.tau_ff[i] == 0);
    }
    direct.write_command(out);
    loop.write_command(received);
    direct.step_physics();
    loop.step_physics();
    CHECK(pose(direct) == pose(loop));
    CHECK(loop.read_telemetry().survived);
  }
  CHECK(damping_frames == 3 && ctrl.policy_ticks() == 53 && ctrl.is_estop_active());
  std::cout << "HG loop: dim=" << runner.input_dim() << ", identical pose rows=" << count + 33
            << ", policy ticks=" << ctrl.policy_ticks() << ", max gravity error=" << max_gravity_error
            << ", latched damping frames=" << damping_frames << '\n';
}
