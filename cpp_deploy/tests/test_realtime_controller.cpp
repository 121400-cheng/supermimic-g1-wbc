// Compile the feedback header and its odometry dependency without a test preamble.
#include "stride_feedback.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

#include "command_transport.hpp"
#include "g1_realtime_controller.hpp"
#include "heading_hold.hpp"
#include "gyro_calibration.hpp"
#include "lock_free_double_buffer.hpp"
#include "unitree_sdk2_adapter.hpp"

using namespace supermimic;
using namespace std::chrono_literals;

namespace {

// Keep checks enabled in Release builds.
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("Check failed: " #expr); } while (false)

class TestPolicy final : public PolicyRunner {
 public:
  explicit TestPolicy(int dim = kBlindInputDim) : dim_(dim) {}
  int input_dim() const noexcept override { return dim_; }
  double infer(const float* obs, int n, float* out) override {
    if (fail) throw std::runtime_error("injected failure");
    CHECK(n == dim_ && n > 0 && n <= static_cast<int>(input.size()));
    std::copy_n(obs, n, input.begin());
    std::fill_n(out, kNumJoints, nan ? std::numeric_limits<float>::quiet_NaN() : obs[kHistFlatDim]);
    return 0.0;
  }
  bool fail{false};
  bool nan{false};
  std::array<float, kFusionInputDim> input{};

 private:
  int dim_;
};

void test_mailbox() {
  struct Payload {
    uint64_t a;
    uint64_t b;
    double val;
    std::array<uint64_t, 128> words;
  };
  LockFreeLatestSlot<Payload> slot;
  Payload p{};
  CHECK(!slot.read(p));
  std::atomic<bool> first_read{false}, done{false};
  std::thread writer([&]() {
    for (uint64_t i = 1; i <= 100000; ++i) {
      Payload packet{i, i * 2, static_cast<double>(i) * 0.5, {}};
      packet.words.fill(i);
      slot.write(packet);
      if (i == 1) {
        while (!first_read.load()) std::this_thread::yield();
      }
    }
    done.store(true);
  });
  uint64_t previous = 0, seq = 0;
  while (!done.load()) {
    if (!slot.read(p, &seq)) continue;
    first_read.store(true);
    CHECK(seq >= previous && seq > 0 && seq <= 100000);
    CHECK(p.a == seq && p.b == seq * 2 && p.val == static_cast<double>(seq) * 0.5);
    for (const auto word : p.words) CHECK(word == seq);
    previous = seq;
  }
  writer.join();
  CHECK(slot.read(p, &seq) && seq == 100000 && p.a == seq);
  CHECK(slot.sequence() == 100000);
  slot.reset();
  CHECK(!slot.read(p) && slot.sequence() == 0);
  slot.write(p);
  CHECK(slot.read(p, &seq) && seq == 1);
}

void check_fault(const G1LowCmd& out) {
  CHECK(out.estop_active);
  for (int j = 0; j < kNumJoints; ++j) {
    CHECK(std::isfinite(out.q_des[j]) && std::isfinite(out.tau_total[j]));
    CHECK(out.kp[j] == 0 && out.kd[j] == G1RealtimeController::Config{}.kd_estop);
    CHECK(out.dq_des[j] == 0 && out.tau_ff[j] == 0);
  }
}

void test_policy_waits() {
  TestPolicy policy;
  G1RealtimeController::Config cfg{};
  cfg.action_scale.fill(1);
  G1RealtimeController ctrl(policy, cfg);
  G1LowState s{};
  ctrl.reset(s);
  const std::array waits{9, 1, 4};
  for (int k = 0; k < 30; ++k) {
    const uint64_t now = k * 2000;
    s.timestamp_us = k < 4 ? 0 : now - 8000;
    const auto out = ctrl.step_replay_500hz(s, {float(1+k/10)}, nullptr, now, {}, waits);
    const uint64_t seq = (k >= 9) + (k >= 11) + (k >= 24);
    CHECK(!out.estop_active && out.policy_seq == seq && out.q_des[0] == float(seq));
    CHECK(ctrl.action_source_us() == (seq > 1 ? (seq-1)*20000-8000 : 0));
    CHECK(policy.input[kHistFlatDim - kNumJoints] == float(k / 10));
  }
  check_fault(ctrl.step_replay_500hz(s, {}, nullptr, 60000, {}, waits));
  s = {};
  for (int invalid : {-1, 0, 10}) {
    ctrl.reset(s);
    check_fault(ctrl.step_replay_500hz(s, {}, nullptr, 0, {}, std::array{invalid}));
  }
  ctrl.reset(s);
  CHECK(!ctrl.step_replay_500hz(s, {3}, nullptr, 0, {}, waits).estop_active);
  check_fault(ctrl.step_sim_500hz(s, {}, nullptr, 2000));
  ctrl.reset(s);
  CHECK(ctrl.step_replay_500hz(s, {4}, nullptr, 0, {}, waits).policy_seq == 0);
  cfg.watchdog_timeout_ms = 4;
  G1RealtimeController fast(policy, cfg);
  fast.reset(s);
  for (int k = 0; k < 4; ++k) {
    s.timestamp_us = k*2000;
    const auto out = fast.step_replay_500hz(s, {3}, nullptr, s.timestamp_us, {}, waits);
    CHECK(out.estop_active == (k == 3));
  }
}

void test_virtual_clock() {
  TestPolicy policy;
  G1RealtimeController::Config cfg{};
  cfg.default_q.fill(0.5f);
  cfg.action_scale.fill(0.25f);
  cfg.kp.fill(2.0f);
  cfg.kd.fill(1.0f);
  cfg.torque_limit.fill(0.25f);
  G1RealtimeController ctrl(policy, cfg);
  G1LowState state{};
  state.q = cfg.default_q;
  ctrl.reset(state);
  for (uint64_t tick = 0; tick <= 20; ++tick) {
    // Delayed sensor FIFO repeats the initial frame on the first two policy ticks.
    const uint64_t now = tick * 2000;
    state.timestamp_us = now > 32000 ? now - 32000 : 0;
    Command4D cmd{};
    cmd.vx = 1.0f + static_cast<float>(tick) / 10.0f;
    const auto out = ctrl.step_sim_500hz(state, cmd, nullptr, now);
    const uint64_t seq = tick / 10 + 1;
    CHECK(!out.estop_active && out.policy_seq == seq && ctrl.policy_ticks() == seq);
    CHECK(ctrl.last_action()[0] == static_cast<float>(seq));
    CHECK(out.q_des[0] == 0.5f + 0.25f * static_cast<float>(seq));
    CHECK(out.tau_total[0] == 0.25f);
    CHECK(ctrl.action_source_us() == (tick < 20 ? 0u : 8000u));
    CHECK(policy.input[kHistFlatDim - kNumJoints] == static_cast<float>(seq - 1));
  }

  // The same sample may drive multiple policy updates, but cannot refresh the watchdog.
  state = G1LowState{};
  ctrl.reset(state);
  for (uint64_t now = 0; now <= 60000; now += 2000) {
    CHECK(!ctrl.step_sim_500hz(state, {}, nullptr, now).estop_active);
  }
  CHECK(ctrl.policy_ticks() == 4 && ctrl.action_source_us() == 0);
  state.timestamp_us = 62000;  // Fresh sensor, stale action.
  check_fault(ctrl.step_sim_500hz(state, {}, nullptr, 62000));
  ctrl.reset(state);
  CHECK(ctrl.policy_ticks() == 0 && ctrl.last_action()[0] == 0);
  CHECK(!ctrl.step_sim_500hz(state, {}, nullptr, 62000).estop_active);
  ctrl.set_simulate_stall(true);
  for (uint64_t now = 64000; now <= 122000; now += 2000) {
    state.timestamp_us = now;
    CHECK(!ctrl.step_sim_500hz(state, {}, nullptr, now).estop_active);
  }
  state.timestamp_us = 124000;
  check_fault(ctrl.step_sim_500hz(state, {}, nullptr, 124000));
  ctrl.set_simulate_stall(false);
  state.timestamp_us = 126000;
  check_fault(ctrl.step_sim_500hz(state, {}, nullptr, 126000));
}

void test_bad_inputs() {
  TestPolicy policy(kPerceptiveInputDim);
  G1RealtimeController ctrl(policy, {});
  std::array<float, kHeightScanDim> scan{};
  G1LowState state{};
  Command4D cmd{};
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  constexpr float inf = std::numeric_limits<float>::infinity();

  ctrl.reset(state);
  check_fault(ctrl.step_sim_500hz(state, cmd, nullptr, 0));
  ctrl.reset(state);
  scan[5] = inf;
  check_fault(ctrl.step_sim_500hz(state, cmd, &scan, 0));
  scan[5] = 0;
  ctrl.reset(state);
  cmd.vy = nan;
  check_fault(ctrl.step_sim_500hz(state, cmd, &scan, 0));
  cmd.vy = 0;

  ctrl.reset(state);
  state.q[2] = nan;
  state.dq[7] = inf;
  check_fault(ctrl.step_sim_500hz(state, cmd, &scan, 0));
  ctrl.reset(state);
  state = G1LowState{};
  check_fault(ctrl.step_sim_500hz(state, cmd, &scan, 0));  // Invalid reset remains latched.
  ctrl.reset(state);
  check_fault(ctrl.step_sim_500hz(state, cmd, &scan, 60001));
  ctrl.reset(state);
  state.timestamp_us = 1;
  check_fault(ctrl.step_sim_500hz(state, cmd, &scan, 0));  // Future sample.
  ctrl.reset(state);
  CHECK(!ctrl.step_sim_500hz(state, cmd, &scan, 1).estop_active);
  state.timestamp_us = 0;
  check_fault(ctrl.step_sim_500hz(state, cmd, &scan, 2));  // Reordered sample.

  ctrl.reset(state);
  policy.nan = true;
  check_fault(ctrl.step_sim_500hz(state, cmd, &scan, 0));
  policy.nan = false;
  policy.fail = true;
  ctrl.reset(state);
  check_fault(ctrl.step_sim_500hz(state, cmd, &scan, 0));
}

void test_scan_clock(int dim) {
  TestPolicy policy(dim);
  G1RealtimeController ctrl(policy, {});
  std::array<float, kHeightScanDim> scan{};
  G1LowState state{};
  ctrl.reset(state);
  for (uint64_t now = 0; now <= 80000; now += 2000) {
    state.timestamp_us = now;
    CHECK(!ctrl.step_sim_500hz(state, {}, &scan, now, 0).estop_active);
  }
  // A stale scan must trip between policy updates, even with fresh proprioception.
  state.timestamp_us = 82000;
  check_fault(ctrl.step_sim_500hz(state, {}, &scan, 82000, 0));
  state.timestamp_us = 84000;
  check_fault(ctrl.step_sim_500hz(state, {}, &scan, 84000, 84000));

  state.timestamp_us = 2000;
  ctrl.reset(state);
  CHECK(!ctrl.step_sim_500hz(state, {}, &scan, 2000, 1000).estop_active);
  state.timestamp_us = 4000;
  check_fault(ctrl.step_sim_500hz(state, {}, &scan, 4000, 999));
  ctrl.reset(state);
  check_fault(ctrl.step_sim_500hz(state, {}, &scan, 4000, 4001));
  ctrl.reset(state);
  CHECK(!ctrl.step_sim_500hz(state, {}, &scan, 4000, 0).estop_active);

  ctrl.reset(state);
  ctrl.start_policy_thread();
  state.timestamp_us = G1RealtimeController::now_us();
  check_fault(ctrl.step_500hz(state, {}, &scan, std::numeric_limits<uint64_t>::max()));
  ctrl.stop_policy_thread();

  TestPolicy blind;
  G1RealtimeController no_scan(blind, {});
  state.timestamp_us = 0;
  no_scan.reset(state);
  CHECK(!no_scan.step_sim_500hz(state, {}, nullptr, 0, 1).estop_active);
}

void test_fusion_observation() {
  for (const int dim : {-1, 935, 998, 1000}) {
    TestPolicy bad(dim);
    bool refused = false;
    try { G1RealtimeController rejected(bad, {}); }
    catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
  }
  TestPolicy legacy(kPerceptiveInputDim), fusion(kFusionInputDim);
  CHECK(legacy.is_perceptive() && fusion.is_perceptive());
  G1RealtimeController baseline(legacy, {}), ctrl(fusion, {});
  std::array<float, kHeightScanDim> scan{};
  for (int r = 0; r < 7; ++r) scan[r * 9 + 3] = -.6f;
  scan[0] = -0.f;
  const Command4D cmd{.8f};
  G1LowState state{};
  baseline.reset(state);
  ctrl.reset(state);
  auto edges = [&] {
    return EdgeHistory::Edges{fusion.input[kPerceptiveInputDim], fusion.input[kPerceptiveInputDim + 1]};
  };
  auto check_edges = [&](float shift) {
    CHECK(std::abs(edges()[0] - (.1375f - shift)) < 1e-6f);
    CHECK(std::abs(edges()[1] - (.3125f - shift)) < 1e-6f);
  };

  // The state lags 4 ms, the scan lags 8 ms, then freezes after two policy samples.
  // Repacking the replay trace must never insert an additional edge measurement.
  for (uint64_t tick = 0; tick <= 40; ++tick) {
    const uint64_t now = 100000 + tick * 2000;
    const uint64_t stamp = tick < 10 ? now - 8000 : 112000;
    state.timestamp_us = now - 4000;
    CHECK(!baseline.step_sim_500hz(state, cmd, &scan, now, stamp).estop_active);
    CHECK(!ctrl.step_sim_500hz(state, cmd, &scan, now, stamp).estop_active);
    CHECK(ctrl.policy_ticks() == tick / 10 + 1);
    if (tick % 10) continue;
    CHECK(std::memcmp(legacy.input.data(), fusion.input.data(), kPerceptiveInputDim * sizeof(float)) == 0);
    CHECK(std::memcmp(scan.data(), fusion.input.data() + kBlindInputDim, scan.size() * sizeof(float)) == 0);
    if (tick == 0) check_edges(.8f * .008f);
    if (tick == 10) check_edges(.8f * .018f);  // Mean of 28 and 8 ms.
    if (tick == 20) check_edges(.8f * .038f);  // A duplicate adds no new weight.
    if (tick == 30) check_edges(.8f * .058f);
    if (tick == 40) CHECK(edges() == EdgeHistory::kUnavailable);  // 68 ms, below scan watchdog.
    std::array<float, kFusionInputDim> packed{};
    ctrl.pack_observation(state, cmd, &scan, packed.data());
    CHECK(packed == fusion.input);
  }

  // The replay path samples immediately and delays only the action release.
  state.timestamp_us = 200000;
  ctrl.reset(state);
  const auto replay = ctrl.step_replay_500hz(state, cmd, &scan, 200000, 192000, std::array{1});
  CHECK(!replay.estop_active && replay.policy_seq == 0);
  check_edges(.8f * .008f);
  state.timestamp_us = 220000;
  ctrl.reset(state);
  CHECK(!ctrl.step_sim_500hz(state, cmd, &scan, 220000, 220000).estop_active);
  check_edges(0.f);  // The previous episode is still in the time window but must be discarded.
  ctrl.reset(state);
  CHECK(!ctrl.step_sim_500hz(state, cmd, &scan, 220000).estop_active);
  CHECK(edges() == EdgeHistory::kUnavailable);
  ctrl.reset(state);
  check_fault(ctrl.step_sim_500hz(state, cmd, nullptr, 220000, 220000));
  ctrl.reset(state);
  scan[0] = std::numeric_limits<float>::quiet_NaN();
  check_fault(ctrl.step_sim_500hz(state, cmd, &scan, 220000, 220000));
}

void test_async_restart(int dim) {
  TestPolicy policy(dim);
  G1RealtimeController::Config cfg{};
  cfg.watchdog_timeout_ms = 5000;  // Avoid making wall-time performance a CI gate.
  cfg.scan_timeout_ms = 5000;
  std::array<float, kHeightScanDim> scan{};
  for (int r = 0; r < 7; ++r) scan[r * 9 + 3] = -.6f;
  const auto* grid = policy.is_perceptive() ? &scan : nullptr;
  G1RealtimeController ctrl(policy, cfg);
  G1LowState state{};
  ctrl.reset(state);
  ctrl.start_policy_thread();
  bool refused = false;
  try {
    ctrl.reset(state);
  } catch (const std::logic_error&) {
    refused = true;
  }
  CHECK(refused);
  state.timestamp_us = G1RealtimeController::now_us();
  const auto source = state.timestamp_us;
  CHECK(!ctrl.step_500hz(state, Command4D{1.0f}, grid, source).estop_active);
  std::array<float, kFusionInputDim> packed{};
  ctrl.pack_observation(state, Command4D{1.0f}, grid, packed.data());
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (!ctrl.policy_ticks() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  std::this_thread::sleep_for(65ms);
  CHECK(ctrl.policy_ticks() == 1);  // No new publication, no heartbeat.
  state.timestamp_us = G1RealtimeController::now_us();
  CHECK(ctrl.step_500hz(state, {}).policy_seq == 1);
  CHECK(ctrl.action_source_us() == source && ctrl.last_action()[0] == 1.0f);
  ctrl.stop_policy_thread();
  CHECK(policy.input == packed);

  ctrl.reset(state);
  ctrl.set_simulate_stall(true);
  ctrl.start_policy_thread();
  state.timestamp_us = G1RealtimeController::now_us();
  const auto after_reset = ctrl.step_500hz(state, {}, grid, state.timestamp_us);
  ctrl.stop_policy_thread();
  CHECK(!after_reset.estop_active && after_reset.policy_seq == 0);
  CHECK(ctrl.policy_ticks() == 0 && ctrl.last_action()[0] == 0);
}

void test_mock_and_stats() {
  UnitreeSdk2Adapter sdk("offline");
  G1LowCmd cmd{};
  cmd.q_des.fill(0.15f);
  sdk.write_command(cmd);
  const uint32_t crc = sdk.last_wire_cmd().crc;
  CHECK(sdk.last_wire_cmd().motor_cmd[0].mode == 1 && crc != 0);
  cmd.estop_active = true;
  sdk.write_command(cmd);
  CHECK(sdk.last_wire_cmd().motor_cmd[0].mode == 0 && sdk.last_wire_cmd().crc != crc);
  const auto stats = G1RealtimeController::compute_stats({10.0, 20.0, 30.0, 40.0, 50.0});
  CHECK(stats.count == 5 && stats.mean_us == 30.0 && stats.p50_us == 30.0);
}

void test_heading() {
  HeadingHold loop;
  G1LowState s{};
  s.projected_gravity = {0, -0.6f, -0.8f};
  s.imu_ang_vel = {0, 0.6f, 0.8f};
  CHECK(loop.update(s, {}).wz == 0);
  s.timestamp_us = 20000;
  CHECK(std::abs(loop.update(s, {}).wz + 0.032) < 1e-6);
  CHECK(std::abs(loop.update(s, {}).wz + 0.032) < 1e-6);  // duplicate
  CHECK(loop.update(s, {0, 0, 0.2f}).wz == 0.2f);
  CHECK(loop.update(s, {}).wz == 0);
}

std::array<std::string, kNumJoints> joint_names() {
  std::array<std::string, kNumJoints> names{
      "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
      "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
      "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint"};
  for (int j = 12; j < kNumJoints; ++j) names[j] = "unused_" + std::to_string(j);
  return names;
}

void test_odometry() {
  auto names = joint_names();
  G1Odometry odom(names);
  G1LowState s{};
  const auto rest = odom.estimate(s);
  CHECK(rest.valid && rest.vx == 0 && rest.vy == 0 && rest.left_weight == 0.5);
  CHECK(rest.height > 0.75 && rest.height < 0.82);
  // A +1 rad/s pitch about the pelvis gives forward speed equal to the
  // vertical lever arm, including when the body is pitched down.
  s.projected_gravity = {0.6f, 0, -0.8f};
  const auto tilted = odom.estimate(s);
  CHECK(tilted.valid && tilted.vx == 0 && tilted.vy == 0);
  s.imu_ang_vel[1] = 1;
  const auto pitch = odom.estimate(s);
  CHECK(pitch.valid && std::abs(pitch.vx - tilted.height) < 1e-6 && pitch.vy == 0);

  s = {};
  s.dq[0] = s.dq[6] = 1;
  const auto forward = odom.estimate(s);
  CHECK(forward.valid && forward.vx > 0.5 && forward.vy == 0);
  s.dq[0] = s.dq[6] = -1;
  CHECK(std::abs(odom.estimate(s).vx + forward.vx) < 1e-9);
  s.q[3] = 0.3f;
  s.dq[6] = 0.3f;
  const auto expected = odom.estimate(s);
  std::reverse(names.begin(), names.end());
  std::reverse(s.q.begin(), s.q.end());
  std::reverse(s.dq.begin(), s.dq.end());
  const auto reversed = G1Odometry(names).estimate(s);
  CHECK(expected.valid && reversed.valid && expected.vx == reversed.vx && expected.vy == reversed.vy);
  CHECK(expected.height == reversed.height && expected.left_weight == reversed.left_weight);
  names.back() = "unknown_joint";
  bool refused = false;
  try { G1Odometry missing(names); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);

  s = {};
  s.projected_gravity = {};
  CHECK(!odom.estimate(s).valid);
  s.projected_gravity = {0, 0, 1};
  CHECK(!odom.estimate(s).valid);
  s = {};
  s.dq[0] = std::numeric_limits<float>::quiet_NaN();
  CHECK(!odom.estimate(s).valid);
}

void test_stride_feedback() {
  StrideFeedback::Config cfg{};
  cfg.crossing_speed = 0.55;
  cfg.crossing_height = 0.69;
  StrideFeedback loop(joint_names(), cfg);
  const Command4D walk{0.75f, 0, 0, 0.73f};
  G1LowState s{};
  s.imu_ang_vel[0] = 1;
  loop.update(s, walk, walk, 0, nullptr);
  s.timestamp_us = 20000;
  const auto corrected = loop.update(s, walk, walk, 0, nullptr);
  CHECK(loop.lateral() < 0 && corrected.vy > 0);
  const double before = loop.lateral();
  CHECK(loop.update(s, walk, walk, 0, nullptr).vy == corrected.vy);
  CHECK(loop.lateral() == before);

  StrideFeedback::Grid scan{};
  scan[2 * 9 + 4] = -0.6f;
  CHECK(!StrideFeedback::depression(scan, cfg.approach));
  s.timestamp_us += 20000;
  loop.update(s, walk, walk, 0, &scan);
  CHECK(loop.blend() == 0);
  scan[3 * 9 + 4] = scan[4 * 9 + 4] = -0.6f;
  CHECK(StrideFeedback::depression(scan, cfg.approach));
  CHECK(!StrideFeedback::depression(scan, 0.30));
  Command4D result{};
  for (int i = 0; i < 10; ++i) {
    s.timestamp_us += 20000;
    result = loop.update(s, walk, walk, 0, &scan);
  }
  CHECK(loop.blend() == 1 && result.vx == 0.55f && result.h_pelvis == 0.69f);
  for (const auto demand : {Command4D{}, Command4D{0.75f, 0, 0.25f},
                             Command4D{0.75f, 0.1f}, Command4D{0.75f, 0, 0, 0.49f}}) {
    const auto cmd = loop.update(s, demand, demand, 0, &scan);
    CHECK(cmd.vx == demand.vx && cmd.vy == demand.vy && cmd.wz == demand.wz);
    CHECK(cmd.h_pelvis == demand.h_pelvis && loop.blend() == 0 && loop.lateral() == 0);
  }

  s = {};
  for (int i = 0; i <= 40; ++i) {
    s.timestamp_us = i * 20000;
    result = loop.update(s, walk, walk, 0, nullptr);
  }
  CHECK(loop.speed() == walk.vx && result.vx == walk.vx);  // ambiguous support
  s.q[3] = 1.0f;
  s.q[4] = -1.0f;
  for (int i = 0; i < 15; ++i) {
    s.timestamp_us += 20000;
    result = loop.update(s, walk, walk, 0, nullptr);
  }
  CHECK(loop.estimate().clearance > 0.025);
  CHECK(loop.speed() < walk.vx && result.vx > walk.vx && result.vx <= walk.vx + 0.12f);
  s.timestamp_us += 62000;
  CHECK(loop.update(s, walk, walk, 0, nullptr).vx == walk.vx);  // Gap resets the filter.
}

G1LowCmd packet_command(uint64_t tick) {
  G1LowCmd cmd{};
  cmd.policy_seq = tick / 10 + 1;
  cmd.q_des.fill(static_cast<float>(tick + 1));
  cmd.kp.fill(1);
  cmd.tau_total[28] = -cmd.q_des[0];
  return cmd;
}

void test_command_fifo() {
  // Compare against the original independent command and source-time queues.
  constexpr uint64_t origin = 9000000;
  for (int ticks : {0, 1, 4, 16}) {
    CommandTransport::Config cfg{};
    cfg.delay_ticks = ticks;
    G1LowCmd idle{};
    idle.q_des.fill(-1);
    CommandTransport link(cfg, idle);
    std::deque<G1LowCmd> commands(ticks, idle);
    std::deque<uint64_t> sources(ticks, 0);
    for (uint64_t k = 0; k < 100; ++k) {
      commands.push_back(packet_command(k));
      sources.push_back(origin + (k / 10) * 20000);
      const auto& rx = link.push(commands.back(), sources.back(), origin + k * 2000);
      CHECK(!rx.cmd.estop_active && rx.cmd.policy_seq == commands.front().policy_seq);
      CHECK(rx.cmd.q_des == commands.front().q_des && rx.cmd.tau_total == commands.front().tau_total);
      CHECK(rx.source_us == sources.front());
      if (rx.seq) CHECK(rx.sent_us + ticks * 2000 == origin + k * 2000);
      commands.pop_front();
      sources.pop_front();
    }
    CHECK(!link.dropped() && !link.rejected());
  }
}

void test_command_jitter_and_loss() {
  CommandTransport::Config cfg{};
  cfg.delay_ticks = 4;
  cfg.jitter_ticks = 2;
  cfg.seed = 1234;
  CommandTransport a(cfg, {}), b(cfg, {});
  uint64_t previous = 0;
  bool early = false, late = false;
  for (uint64_t k = 0; k < 500; ++k) {
    const auto cmd = packet_command(k);
    const auto& x = a.push(cmd, (k / 10) * 20000, k * 2000);
    const auto& y = b.push(cmd, (k / 10) * 20000, k * 2000);
    CHECK(!x.cmd.estop_active && x.seq == y.seq && x.seq >= previous);
    if (x.seq != previous) {
      const auto delay = k + 1 - x.seq;
      CHECK(delay >= 2 && delay <= 6);
      CHECK(x.sent_us == (x.seq - 1) * 2000 && x.cmd.q_des[0] == static_cast<float>(x.seq));
      early |= delay < 4;
      late |= delay > 4;
    }
    previous = x.seq;
  }
  CHECK(early && late && a.rejected() > 0 && a.rejected() == b.rejected());

  cfg = {};
  cfg.delay_ticks = 1;
  cfg.drop_start = 2;
  cfg.drop_ticks = 3;
  CommandTransport burst(cfg, {});
  const uint64_t expected[]{0, 1, 2, 2, 2, 2, 6};
  for (uint64_t k = 0; k < std::size(expected); ++k) {
    const auto& rx = burst.push(packet_command(k), 0, k * 2000);
    CHECK(!rx.cmd.estop_active && rx.seq == expected[k]);
  }
  CHECK(burst.dropped() == 3);
}

void test_command_watchdogs() {
  CommandTransport::Config cfg{};
  cfg.delay_ticks = 2;
  cfg.freeze_tick = 2;
  cfg.send_timeout_us = 8000;
  CommandTransport frozen(cfg, {});
  for (uint64_t k = 0; k <= 5; ++k) {
    const auto& rx = frozen.push(packet_command(k), 0, k * 2000);
    CHECK(!rx.cmd.estop_active);
    if (k >= 3) CHECK(rx.seq == 2 && rx.sent_us == 2000);
  }
  check_fault(frozen.push(packet_command(6), 0, 12000).cmd);
  CHECK(std::string_view(frozen.reason()) == "send_timeout");

  cfg = {};
  cfg.source_timeout_us = 8000;
  CommandTransport expired(cfg, {});
  for (uint64_t k = 0; k <= 4; ++k)
    CHECK(!expired.push(packet_command(k), 0, k * 2000).cmd.estop_active);
  check_fault(expired.push(packet_command(5), 0, 10000).cmd);
  CHECK(expired.push(packet_command(6), 0, 12000).seq == 5);  // Expired packet was never accepted.
  check_fault(expired.push(packet_command(10), 20000, 20000).cmd);
  CHECK(std::string_view(expired.reason()) == "source_timeout");

  CommandTransport ordered({}, {});
  CHECK(ordered.push(packet_command(10), 20000, 20000).seq == 1);
  CHECK(ordered.push(packet_command(0), 0, 22000).seq == 1);
  CHECK(ordered.push(packet_command(20), 19000, 24000).seq == 1);
  CHECK(ordered.push(packet_command(10), 25000, 25000).seq == 1);  // Same policy, new stamp.
  CHECK(ordered.rejected() == 3);
  check_fault(ordered.push(packet_command(20), 26001, 26000).cmd);
  CHECK(std::string_view(ordered.reason()) == "invalid");

  CommandTransport corrupt({}, {});
  auto bad = packet_command(0);
  bad.tau_ff[3] = std::numeric_limits<float>::quiet_NaN();
  check_fault(corrupt.push(bad, 0, 0).cmd);

  cfg = {};
  cfg.delay_ticks = 4;
  cfg.freeze_tick = 1;
  CommandTransport local(cfg, {});
  CHECK(!local.push(packet_command(0), 0, 0).cmd.estop_active);
  auto stop = packet_command(1);
  stop.estop_active = true;
  check_fault(local.push(stop, 0, 2000).cmd);
  check_fault(local.push(packet_command(4), 0, 8000).cmd);
  CHECK(std::string_view(local.reason()) == "local_stop");
}

void test_stationary_gyro() {
  auto rejects = [](auto call) {
    try { call(); } catch (const std::invalid_argument&) { return true; }
    return false;
  };
  StationaryGyro cal;
  CHECK(rejects([&] { cal.bias(); }));
  G1LowState s{};
  for (unsigned i = 0; i < StationaryGyro::samples; ++i) {
    s.timestamp_us = i * 2000;
    s.imu_ang_vel = {0.001f, -0.005f, i % 2 ? -0.03f : 0.01f};
    cal.observe(s);
    if (i == 0) CHECK(rejects([&] { cal.observe(s); }));
  }
  CHECK(std::abs(cal.bias()[2] + 0.01f) < 1e-7f);
  CHECK(std::abs(cal.bias()[1] + 0.005f) < 1e-7f);
  CHECK(rejects([&] { cal.observe(s); }));
  StationaryGyro moving;
  s.dq[3] = 0.4f;
  CHECK(rejects([&] { moving.observe(s); }));
  s.dq[3] = 0;
  s.imu_ang_vel[0] = std::numeric_limits<float>::quiet_NaN();
  CHECK(rejects([&] { moving.observe(s); }));
  for (unsigned i = 0; i < StationaryGyro::samples; ++i) {
    s.timestamp_us = i * 2000;
    s.imu_ang_vel[0] = i % 2 ? -0.08f : 0.08f;
    moving.observe(s);
  }
  CHECK(rejects([&] { moving.bias(); }));
  StationaryGyro stable(true), drift(true);
  CHECK(stable.required() == 10000);
  for (unsigned i = 0; i < stable.required(); ++i) {
    s.timestamp_us = i * 2000;
    const float error = (i / StationaryGyro::block) % 2 ? -0.001f : 0.001f;
    s.imu_ang_vel = {0.0001f + error, 0, -0.006f + error};
    stable.observe(s);
    s.imu_ang_vel[1] = i < 5000 ? -0.001f : 0.001f;
    drift.observe(s);
  }
  CHECK(stable.bias()[0] == 0);
  CHECK(std::abs(stable.bias()[2] + 0.006f) < 1e-7f);
  CHECK(rejects([&] { drift.bias(); }));
}

}  // namespace

int main() {
  test_stationary_gyro();
  test_mailbox();
  test_virtual_clock();
  test_policy_waits();
  test_bad_inputs();
  test_scan_clock(kPerceptiveInputDim);
  test_scan_clock(kFusionInputDim);
  test_fusion_observation();
  test_async_restart(kBlindInputDim);
  test_async_restart(kFusionInputDim);
  test_mock_and_stats();
  test_heading();
  test_odometry();
  test_stride_feedback();
  test_command_fifo();
  test_command_jitter_and_loss();
  test_command_watchdogs();
  std::cout << "Controller, command link, odometry, feedback, mock and timing checks passed\n";
}
