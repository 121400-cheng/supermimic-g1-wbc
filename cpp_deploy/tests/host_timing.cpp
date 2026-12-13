// Offline observer for the two frozen flat profiles in tools/eval_ascent.py.
// Links the original controller and MuJoCo backend. No logging in the tick loop.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "command_transport.hpp"
#include "heading_hold.hpp"
#include "mujoco_backend.hpp"
#include "sensor_frontend.hpp"
#include "stride_feedback.hpp"

using namespace supermimic;

namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr int steps = 3000;
constexpr int period = 10;
using Action = std::array<float, kNumJoints>;

struct Call {
  std::array<float, kPerceptiveInputDim> input{};
  Action output{};
  uint64_t enter{}, returned{};
  double ort_us{};
};

// Only the inference thread touches calls until stop_policy_thread joins it.
struct Observer final : PolicyRunner {
  OnnxPolicyRunner runner;
  std::vector<Call> calls;
  bool stall;
  explicit Observer(const char* path, bool inject) :
      runner(path, 1), stall(inject) {
    if (runner.input_dim() != kPerceptiveInputDim) throw std::invalid_argument("Expected 997 inputs");
    calls.reserve(steps / period);
  }
  int input_dim() const noexcept override { return runner.input_dim(); }
  double infer(const float* obs, int dim, float* result) override {
    auto& c = calls.emplace_back();
    c.enter = G1RealtimeController::now_us();
    if (stall && calls.size() == 6) std::this_thread::sleep_for(75ms);
    c.ort_us = runner.infer(obs, dim, result);
    c.returned = G1RealtimeController::now_us();
    std::copy_n(obs, dim, c.input.begin());
    std::copy_n(result, kNumJoints, c.output.begin());
    return c.ort_us;
  }
};

struct Tick {
  uint64_t now{}, sample{}, scan{}, issued{}, applied{}, source{}, sent{}, rx{}, written{}, finished{};
  int64_t late{};
  bool stopped{}, survived{};
  double x{}, y{};
  Action q_des{};
};

void run(const std::string& prefix, const char* scene, const char* model, const char* meta,
         bool delayed, const std::string& mode) {
  const bool async = mode != "virtual";
  const bool stall = mode == "stall";
  const auto config = MuJoCoBackend::load_meta_file(meta);
  MuJoCoBackend plant(scene, config);
  const auto cfg = plant.config();
  Observer observer(model, stall);
  G1RealtimeController ctrl(observer, cfg);
  HeadingHold heading;
  StrideFeedback feedback(config.joint_names, {});
  Command4D demand{.75f, 0, 0, .73f};
  G1LowCmd idle{};
  idle.q_des = cfg.default_q;
  idle.kp = cfg.kp;
  idle.kd = cfg.kd;
  CommandTransport::Config link;
  link.delay_ticks = delayed ? 4 : 0;
  CommandTransport transport(link, idle);
  std::vector<Tick> log(steps);
  std::array<G1LowState, 5> states{};
  ScanHistory history;
  struct Scan { ScanHistory::Grid grid{}; uint64_t stamp{}; };
  std::array<Scan, 2> scans{};
  auto capture = [&](Scan& scan, uint64_t now) {
    ScanHistory::Mask valid{};
    plant.compute_height_scan(scan.grid, &valid);
    scan.grid = history.update(now, scan.grid, valid);
    scan.stamp = now;
  };
  plant.read_state(states[0]);
  capture(scans[0], async ? ctrl.now_us() : 0);
  states[0].timestamp_us = scans[0].stamp = scans[1].stamp = async ? ctrl.now_us() : 0;
  ctrl.reset(states[0]);
  if (async) ctrl.start_policy_thread();
  const auto start = Clock::now();
  for (int k = 0; k < steps; ++k) {
    auto& t = log[k];
    const auto deadline = start + 2ms * k;
    if (async) std::this_thread::sleep_until(deadline);
    t.now = async ? ctrl.now_us() : 2000ull * k;
    t.late = async ? std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-deadline).count() : 0;
    if (k) {
      auto& current = states[k % 5];
      plant.read_state(current);
      current.timestamp_us = t.now;
      if (k % period == 0) capture(scans[k / period % 2], t.now);
    }
    const auto& state = states[std::max(0, k - link.delay_ticks) % 5];
    const auto& scan = scans[(k / period + int(delayed)) % 2];
    t.sample = state.timestamp_us;
    t.scan = scan.stamp;
    const auto held = heading.update(state, demand);
    const auto cmd = feedback.update(state, demand, held, heading.relative_yaw(), &scan.grid);
    const auto out = async ? ctrl.step_500hz(state, cmd, &scan.grid, t.scan)
                           : ctrl.step_sim_500hz(state, cmd, &scan.grid, t.now, t.scan);
    t.issued = out.policy_seq;
    t.rx = async ? ctrl.now_us() : t.now;
    const auto& packet = transport.push(out, ctrl.action_source_us(), t.rx);
    const auto& motor = packet.cmd;
    plant.write_command(motor);
    t.written = async ? ctrl.now_us() : t.now;
    t.applied = motor.policy_seq;
    t.q_des = motor.q_des;
    t.source = packet.source_us;
    t.sent = packet.sent_us;
    t.stopped = motor.estop_active;
    if (t.stopped) {
      for (int j=0; j<kNumJoints; ++j)
        if (motor.kp[j] || motor.kd[j] != cfg.kd_estop || motor.tau_ff[j] || motor.dq_des[j])
          throw std::runtime_error("Incorrect simulated damping");
    }
    plant.step_physics();
    const auto tel = plant.read_telemetry();
    t.finished = async ? ctrl.now_us() : t.now;
    t.x = tel.x;
    t.y = tel.y;
    t.survived = tel.survived;
    if (t.stopped || !t.survived) {
      log.resize(k+1);
      break;
    }
  }
  ctrl.stop_policy_thread();
  std::ofstream ticks(prefix + ".ticks.csv"), calls(prefix + ".calls.csv");
  ticks.exceptions(std::ios::badbit | std::ios::failbit);
  calls.exceptions(std::ios::badbit | std::ios::failbit);
  ticks << std::setprecision(14)
        << "k,now_us,sample_us,scan_us,policy_seq,applied_seq,source_us,sent_us,rx_us,write_us,finish_us,"
           "late_us,stop,survived,x,y\n";
  for (size_t k = 0; k < log.size(); ++k) {
    const auto& t = log[k];
    // A sequence number only counts as effective after all targets match exactly.
    if (!t.stopped) {
      for (int j=0; j<kNumJoints; ++j) {
        const float a = t.applied ? observer.calls.at(t.applied-1).output[j] : 0.f;
        if (t.q_des[j] != cfg.default_q[j] + cfg.action_scale[j]*a)
          throw std::runtime_error("Applied target did not match inference");
      }
    }
    ticks << k << ',' << t.now << ',' << t.sample << ',' << t.scan << ',' << t.issued << ','
          << t.applied << ',' << t.source << ',' << t.sent << ',' << t.rx << ',' << t.written << ','
          << t.finished << ',' << t.late << ',' << t.stopped << ',' << t.survived << ',' << t.x << ',' << t.y << '\n';
  }
  ticks.close();
  calls << std::setprecision(12) << "seq,enter_us,returned_us,ort_us,idle_ort_us\n";
  // Replay the exact same 997 floats at 50 Hz after simulation has stopped.
  // A fresh CPU session includes a first call in both series.
  const bool replay = async && !stall;
  std::unique_ptr<OnnxPolicyRunner> idle_runner;
  if (replay) idle_runner = std::make_unique<OnnxPolicyRunner>(model, 1);
  const auto origin = Clock::now();
  for (size_t i = 0; i < observer.calls.size(); ++i) {
    const auto& c = observer.calls[i];
    double idle_us = 0;
    if (replay) {
      std::this_thread::sleep_until(origin + 20ms*i);
      Action output{};
      idle_us = idle_runner->infer(c.input.data(), kPerceptiveInputDim, output.data());
      if (output != c.output) throw std::runtime_error("Standalone outputs changed");
    }
    calls << i+1 << ',' << c.enter << ',' << c.returned << ',' << c.ort_us << ',' << idle_us << '\n';
  }
  calls.close();
  std::cout << observer.runner.ort_version() << ' ' << mj_versionString() << ' ' << transport.reason() << '\n';
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 7 || (std::string(argv[5]) != "clean" && std::string(argv[5]) != "delay") ||
        (std::string(argv[6]) != "virtual" && std::string(argv[6]) != "async" && std::string(argv[6]) != "stall"))
      throw std::invalid_argument("prefix scene model meta clean|delay virtual|async|stall");
    run(argv[1], argv[2], argv[3], argv[4], std::string(argv[5]) == "delay", argv[6]);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
