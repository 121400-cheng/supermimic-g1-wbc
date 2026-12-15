#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

#include "mujoco_backend.hpp"
#include "heading_hold.hpp"
#include "gyro_calibration.hpp"
#include "sensor_frontend.hpp"
#include "command_transport.hpp"
#include "stride_feedback.hpp"
#ifdef G1_REBOUND
#include "loop.hpp"
#endif

using namespace supermimic;

namespace {
using Clock = std::chrono::steady_clock;
struct Scan {
  std::array<float, kHeightScanDim> grid{};
  uint64_t stamp = 0;
};

struct Options {
  int sensor = 0, actuator = 0, scan = 0, scan_period = 10;
  int freeze = -1, freeze_scan = -1;
  unsigned seed = 11;
  bool async = false, heading_hold = false, noise = false, imu_heading = false;
  bool bias = false, dropout = false;
  bool masked_scan = false, occluded = false;
  std::optional<double> fixture_error_mrad;
  bool calibrate_gyro = false, checked_gyro = false;
  float gyro_z = 0.01f;
  bool feedback = false;
  StrideFeedback::Config gains;
  CommandTransport::Config link;
  double motor_tau_ms = 0;
  double play_mrad = 0, passive_fraction = 0;
  std::string servo_report;
  std::string drive_profile = "nominal", drive_report;
  std::string scan_mode = "terrain";
  std::string trace, pose_log, policy_waits;
#ifdef G1_REBOUND
  std::string response, durations, fallback, diagnostics;
#endif
};

template <typename T>
T number(std::string_view s) {
  T x{};
  const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), x);
  if (error != std::errc{} || end != s.data() + s.size() || !std::isfinite(x))
    throw std::invalid_argument("Invalid argument: " + std::string(s));
  return x;
}

Options options(int argc, char** argv) {
  Options opt;
  for (int i = 10; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "--async") opt.async = true;
    else if (key == "--heading-hold") opt.heading_hold = true;  // historical oracle-assisted test only
    else if (key == "--noise") opt.noise = true;
    else if (key == "--imu-heading") opt.imu_heading = true;
    else if (key == "--bias") opt.bias = true;
    else if (key == "--calibrate-gyro") opt.calibrate_gyro = true;
    else if (key == "--calibrate-gyro-checked") opt.checked_gyro = true;
    else if (key == "--dropout") opt.dropout = true;
    else if (key == "--masked-scan") opt.masked_scan = true;
    else if (key == "--occluded") opt.occluded = true;
    else if (key == "--feedback") opt.feedback = true;
    else if (++i == argc) throw std::invalid_argument("Missing value for " + key);
#ifdef G1_REBOUND
    else if (key == "--response") opt.response = argv[i];
    else if (key == "--durations") opt.durations = argv[i];
    else if (key == "--fallback") opt.fallback = argv[i];
    else if (key == "--diagnostics") opt.diagnostics = argv[i];
#endif
    else if (key == "--trace") opt.trace = argv[i];
    else if (key == "--pose-log") opt.pose_log = argv[i];
    else if (key == "--policy-waits") {
      opt.policy_waits = argv[i];
      if (opt.policy_waits.empty()) throw std::invalid_argument("Missing policy wait file");
    }
    else if (key == "--scan-mode") opt.scan_mode = argv[i];
    else if (key == "--seed") opt.seed = number<unsigned>(argv[i]);
    else if (key == "--bias-gyro-z") opt.gyro_z = number<float>(argv[i]);
    else if (key == "--fixture-error-mrad") opt.fixture_error_mrad = number<double>(argv[i]);
    else if (key == "--motor-tau-ms") opt.motor_tau_ms = number<double>(argv[i]);
    else if (key == "--play-mrad") opt.play_mrad = number<double>(argv[i]);
    else if (key == "--passive-friction-fraction") opt.passive_fraction = number<double>(argv[i]);
    else if (key == "--servo-report") opt.servo_report = argv[i];
    else if (key == "--drive-profile") opt.drive_profile = argv[i];
    else if (key == "--drive-report") opt.drive_report = argv[i];
    else if (key == "--speed-gain") opt.gains.speed_gain = number<double>(argv[i]);
    else if (key == "--lateral-gain") opt.gains.lateral_gain = number<double>(argv[i]);
    else if (key == "--cross-vx") opt.gains.crossing_speed = number<double>(argv[i]);
    else if (key == "--cross-height") opt.gains.crossing_height = number<double>(argv[i]);
    else if (key == "--approach") opt.gains.approach = number<double>(argv[i]);
    else {
      const int ms = number<int>(argv[i]);
      if (ms < 0 || ms % 2 || ms > 600000) throw std::invalid_argument("Expected nonnegative 2 ms multiples");
      const int ticks = ms / 2;
      if (key == "--sensor-ms") opt.sensor = ticks;
      else if (key == "--actuator-ms") opt.actuator = ticks;
      else if (key == "--scan-ms") opt.scan = ticks;
      else if (key == "--scan-period-ms" && ticks > 0) opt.scan_period = ticks;
      else if (key == "--freeze-ms") opt.freeze = ticks;
      else if (key == "--freeze-scan-ms") opt.freeze_scan = ticks;
      else if (key == "--jitter-ms") opt.link.jitter_ticks = ticks;
      else if (key == "--drop-at-ms") opt.link.drop_start = ticks;
      else if (key == "--drop-ms") opt.link.drop_ticks = ticks;
      else if (key == "--freeze-command-ms") opt.link.freeze_tick = ticks;
      else if (key == "--source-timeout-ms") opt.link.source_timeout_us = 1000ULL * ms;
      else if (key == "--send-timeout-ms") opt.link.send_timeout_us = 1000ULL * ms;
      else throw std::invalid_argument("Unknown option or invalid value: " + key);
    }
  }
  if (opt.async && !opt.trace.empty())
    throw std::invalid_argument("Deterministic traces require the virtual clock");
  if (!opt.policy_waits.empty() && (opt.async || !opt.trace.empty()))
    throw std::invalid_argument("Policy wait replay requires virtual time without synchronous traces");
  if (opt.feedback) opt.imu_heading = true;
  if (opt.checked_gyro && opt.calibrate_gyro)
    throw std::invalid_argument("Select one calibration method");
  if (opt.checked_gyro) opt.calibrate_gyro = true;
  if (opt.fixture_error_mrad && (*opt.fixture_error_mrad < 0 || *opt.fixture_error_mrad > 10))
    throw std::invalid_argument("Fixture error bound must be between 0 and 10 mrad");
  if ((!opt.bias && opt.gyro_z != 0.01f) || std::abs(opt.gyro_z) > 0.1f)
    throw std::invalid_argument("--bias-gyro-z requires --bias and magnitude <= 0.1 rad/s");
  if (!opt.feedback && opt.gains.crossing_speed != 0)
    throw std::invalid_argument("--cross-vx requires --feedback");
  if ((opt.link.drop_start >= 0) != (opt.link.drop_ticks > 0))
    throw std::invalid_argument("Set both --drop-at-ms and --drop-ms");
  opt.link.seed = opt.seed;
  opt.link.delay_ticks = opt.actuator;
  if (opt.imu_heading && opt.heading_hold)
    throw std::invalid_argument("Select only one heading source");
  if (opt.scan_mode != "terrain" && opt.scan_mode != "zero" && opt.scan_mode != "shuffle")
    throw std::invalid_argument("Expected terrain, zero or shuffle");
  return opt;
}

// Each slot contains the original acquisition timestamp. Holding a frame cannot renew it.
template <class T>
struct Delay {
  std::vector<T> ring;
  size_t index = 0;
  Delay(int ticks, T initial) : ring(ticks, initial) {}
  T push(T sample) {
    if (!ring.empty()) {
      std::swap(sample, ring[index]);
      index = (index + 1) % ring.size();
    }
    return sample;
  }
};

// Hypothetical white noise in the estimator outputs, in SI units. No hardware fit.
struct Noise {
  std::mt19937 rng;
  std::normal_distribution<float> gaussian{0, 1};
  void perturb(G1LowState& s) {
    float norm = 0;
    for (float& x : s.projected_gravity) {
      x += 0.005f * gaussian(rng);
      norm += x * x;
    }
    for (float& x : s.projected_gravity) x /= std::sqrt(norm);
    for (float& x : s.imu_ang_vel) x += 0.02f * gaussian(rng);
    for (float& x : s.q) x += 0.002f * gaussian(rng);
    for (float& x : s.dq) x += 0.05f * gaussian(rng);
  }
  void perturb(Scan& s) {
    for (float& x : s.grid) x = std::clamp(x + 0.01f * gaussian(rng), -0.60f, 0.50f);
  }
};

void record(std::ofstream& file, uint64_t now, const G1LowState& s, const Command4D& cmd,
            const Scan& scan, const auto& ctrl, const G1LowCmd& out) {
  static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
  auto write = [&](const auto& x) { file.write(reinterpret_cast<const char*>(&x), sizeof(x)); };
  write(now);
  write(s.timestamp_us);
  write(s.projected_gravity);
  write(s.imu_ang_vel);
  write(s.q);
  write(s.dq);
  write(std::array<float, 4>{cmd.vx, cmd.vy, cmd.wz, cmd.h_pelvis});
  write(scan.grid);
  write(scan.stamp);
  write(ctrl.last_action());
  write(out.q_des);
}

int run(int argc, char** argv) {
  if (argc < 10) throw std::invalid_argument(
      "Usage: g1_cpp_sim scene.mjb policy.onnx meta.txt duration_s vx vy wz height out.csv "
      "[--sensor-ms N] [--actuator-ms N] [--scan-ms N] [--scan-period-ms N] [--noise] [--seed N] [--policy-waits FILE] "
      "[--freeze-ms N] [--freeze-scan-ms N] [--async] [--trace out.bin] [--pose-log poses.bin] [--heading-hold | --imu-heading] "
      "[--bias [--bias-gyro-z W]] [--calibrate-gyro | --calibrate-gyro-checked] [--dropout] [--scan-mode terrain|zero|shuffle] [--feedback] [--speed-gain K] "
      "[--lateral-gain K] [--cross-vx V] [--cross-height H] [--approach M] [--motor-tau-ms N] "
      "[--drive-profile nominal|speed|deadzone|friction|thermal|combined] [--drive-report out.json] "
      "[--play-mrad HALF_WIDTH] [--passive-friction-fraction RATIO] [--servo-report out.json] "
      "[--masked-scan] [--occluded] [--fixture-error-mrad E] "
      "[--jitter-ms N] [--drop-at-ms N --drop-ms N] [--freeze-command-ms N] "
      "[--source-timeout-ms N] [--send-timeout-ms N]");
  const auto opt = options(argc, argv);
#ifdef G1_REBOUND
  if (opt.async || !opt.policy_waits.empty() || opt.heading_hold || !opt.trace.empty())
    throw std::invalid_argument("Rebound requires its own virtual clock and diagnostics");
  if (opt.diagnostics.empty() || std::filesystem::exists(opt.diagnostics) ||
      std::filesystem::exists(argv[9]) || std::filesystem::weakly_canonical(std::filesystem::absolute(argv[9])) ==
      std::filesystem::weakly_canonical(std::filesystem::absolute(opt.diagnostics)))
    throw std::invalid_argument("Expected separate new CSV and diagnostics paths");
#endif
  const double seconds = number<double>(argv[4]);
  if (seconds <= 0 || seconds > 600 || std::abs(seconds * 500 - std::round(seconds * 500)) > 1e-8)
    throw std::invalid_argument("Expected 0 < duration <= 600 s in 2 ms increments");
  const int steps = static_cast<int>(std::round(seconds * 500));
  std::vector<int> waits;
  if (!opt.policy_waits.empty()) {
    std::ifstream file(opt.policy_waits);
    if (!file) throw std::invalid_argument("Cannot open policy waits");
    if (std::filesystem::exists(argv[9]) && std::filesystem::equivalent(argv[9], opt.policy_waits))
      throw std::invalid_argument("Policy waits and output CSV must be separate files");
    for (std::string token; file >> token;) {
      int ticks = number<int>(token);
      if (ticks < 1 || ticks >= 10 || waits.size() >= 30000)
        throw std::invalid_argument("Expected at most 30000 policy waits of 1..9 ticks");
      waits.push_back(ticks);
    }
    if (!file.eof() || waits.size() < static_cast<size_t>((steps + 9) / 10))
      throw std::invalid_argument("Missing policy wait samples");
  }
  const Command4D demand{number<float>(argv[5]), number<float>(argv[6]),
                         number<float>(argv[7]), number<float>(argv[8])};
  const auto meta = MuJoCoBackend::load_meta_file(argv[3]);
  MuJoCoBackend plant(argv[1], meta);
  plant.set_motor_tau_ms(opt.motor_tau_ms);
  plant.set_drive_profile(opt.drive_profile);
  ServoStress<kNumJoints> servo(opt.play_mrad, opt.passive_fraction, meta.default_jpos);
  const bool servo_enabled = opt.play_mrad || opt.passive_fraction || !opt.servo_report.empty();
  std::ofstream servo_report;
  if (!opt.servo_report.empty()) {
    namespace fs = std::filesystem;
    const auto path = fs::weakly_canonical(fs::absolute(opt.servo_report));
    const auto clashes = [&path](const std::string& other) {
      return !other.empty() && path == fs::weakly_canonical(fs::absolute(other));
    };
    if (fs::exists(path) || clashes(argv[9]) || clashes(opt.trace) || clashes(opt.pose_log) ||
        clashes(opt.drive_report))
      throw std::invalid_argument("--servo-report requires a separate new file");
    servo_report.exceptions(std::ios::failbit | std::ios::badbit);
    servo_report.open(path);
  }
  std::ofstream poses;
  if (!opt.pose_log.empty()) {
    namespace fs = std::filesystem;
    const auto path = fs::weakly_canonical(fs::absolute(opt.pose_log));
    if (fs::exists(path) || path == fs::weakly_canonical(fs::absolute(argv[9])) ||
        (!opt.trace.empty() && path == fs::weakly_canonical(fs::absolute(opt.trace))) ||
        (!opt.drive_report.empty() && path == fs::weakly_canonical(fs::absolute(opt.drive_report))))
      throw std::invalid_argument("--pose-log requires a separate new file");
    poses.exceptions(std::ios::failbit | std::ios::badbit);
    poses.open(path, std::ios::binary);
    plant.write_pose(poses);  // t = 0. Subsequent rows align with the CSV.
  }
  std::ofstream drive_report;
  if (!opt.drive_report.empty()) {
    namespace fs = std::filesystem;
    const auto path = fs::weakly_canonical(fs::absolute(opt.drive_report));
    if (fs::exists(path) || path == fs::weakly_canonical(fs::absolute(argv[9])) ||
        (!opt.trace.empty() && path == fs::weakly_canonical(fs::absolute(opt.trace))))
      throw std::invalid_argument("--drive-report requires a separate new file");
    drive_report.exceptions(std::ios::failbit | std::ios::badbit);
    drive_report.open(path);
  }
  OnnxPolicyRunner runner(argv[2], 1);
  const bool perceptive = runner.is_perceptive();
  if (!perceptive && (opt.freeze_scan >= 0 || opt.scan_mode != "terrain" || opt.dropout ||
                      opt.masked_scan || opt.occluded))
    throw std::invalid_argument("No scanner in blind policy");
  const auto cfg = plant.config();
#ifdef G1_REBOUND
  rebound::Controller ctrl(runner, cfg, opt.response, opt.durations, opt.fallback, opt.diagnostics);
#else
  G1RealtimeController ctrl(runner, cfg);
#endif
  HeadingHold heading;
  StrideFeedback feedback(meta.joint_names, opt.gains);
  Noise sensors{std::mt19937(opt.seed)}, scanner{std::mt19937(opt.seed ^ 0x75ac1u)};
  G1LowState fresh{};
  Scan latest{};
  std::mt19937 calibration(opt.seed ^ 0xc011u);
  std::array<float, kNumJoints> offsets{};
  if (opt.bias)
    for (float& offset : offsets) offset = std::uniform_real_distribution<float>(-0.01f, 0.01f)(calibration);
  StationaryGyro::Bias gyro_correction{};
  JointReference::Angles joint_correction{};
  auto acquire = [&](Noise& source) {
    plant.read_state(fresh);
    if (opt.noise) source.perturb(fresh);
    if (opt.bias) {
      for (int j = 0; j < kNumJoints; ++j) fresh.q[j] += offsets[j];
      fresh.imu_ang_vel[2] += opt.gyro_z;
    }
  };
  if (opt.calibrate_gyro || opt.fixture_error_mrad) {
    // Synthetic fixed fixture before t=0. A separate stream keeps subsequent
    // noise paired across the calibrated and uncalibrated trials.
    StationaryGyro estimator(opt.checked_gyro);
    auto reference = cfg.default_q;
    if (opt.fixture_error_mrad) {
      std::mt19937 fixture(opt.seed ^ 0x77d945u);
      for (auto& q : reference)
        q += std::uniform_real_distribution<float>(-1,1)(fixture) * (*opt.fixture_error_mrad * .001);
    }
    JointReference joints(reference);
    Noise stationary{std::mt19937(opt.seed ^ 0x89ea77u)};
    for (unsigned k = 0; k < estimator.required(); ++k) {
      acquire(stationary);
      fresh.timestamp_us = 2000ULL * k;
      if (opt.calibrate_gyro) estimator.observe(fresh);
      if (opt.fixture_error_mrad) joints.observe(fresh);
    }
    if (opt.calibrate_gyro) gyro_correction = estimator.bias();
    if (opt.fixture_error_mrad) joint_correction = joints.correction();
    std::cout << std::setprecision(10) << "gyro_estimate " << gyro_correction[0] << ' '
              << gyro_correction[1] << ' ' << gyro_correction[2] << '\n';
  }
  auto sample_state = [&] {
    acquire(sensors);
    if (opt.fixture_error_mrad)
      for (int j = 0; j < kNumJoints; ++j) fresh.q[j] -= joint_correction[j];
    if (opt.calibrate_gyro)
      for (int j = 0; j < 3; ++j) fresh.imu_ang_vel[j] -= gyro_correction[j];
  };
  ScanHistory history;
  std::mt19937 occlusion(opt.seed ^ 0x649aab1u);
  auto sample_scan = [&](uint64_t stamp) {
    ScanHistory::Mask valid;
    valid.fill(true);
    plant.compute_height_scan(latest.grid, opt.masked_scan ? &valid : nullptr);
    if (opt.noise) scanner.perturb(latest);
    if (opt.dropout)
      for (auto& cell : valid) if (std::bernoulli_distribution(0.02)(scanner.rng)) cell = false;
    if (opt.occluded && std::bernoulli_distribution(0.15)(occlusion)) {
      const auto x = std::uniform_int_distribution<int>(0,6)(occlusion);
      const auto y = std::uniform_int_distribution<int>(0,4)(occlusion);
      for (int i=y; i<y+3; ++i)
        for (int j=x; j<x+3; ++j) valid[9*i+j] = false;
    }
    if (opt.masked_scan) latest.grid = history.update(stamp, latest.grid, valid);
    else for (int i=0; i<kHeightScanDim; ++i) if (!valid[i]) latest.grid[i] = -.60f;
    if (opt.scan_mode == "zero") latest.grid.fill(0);
    // Same permutation on every acquisition, preserving the multiset of heights.
    if (opt.scan_mode == "shuffle")
      std::shuffle(latest.grid.begin(), latest.grid.end(), std::mt19937(opt.seed));
  };
  sample_state();
  if (perceptive) sample_scan(opt.async ? G1RealtimeController::now_us() : 0);
  G1LowCmd idle{};
  idle.q_des = cfg.default_q;
  idle.kp = cfg.kp;
  idle.kd = cfg.kd;
  CommandTransport transport(opt.link, idle);
  std::ofstream csv(argv[9]), trace;
  csv.exceptions(std::ios::failbit | std::ios::badbit);
  if (!opt.trace.empty()) {
    trace.open(opt.trace, std::ios::binary);
    trace.exceptions(std::ios::failbit | std::ios::badbit);
  }
  csv << std::setprecision(10)
      << "t,x,y,z_pelvis,z_stance,h_rel,vx_heading,power_W,survived,stop,policy_seq,"
         "applied_seq,sensor_age_us,action_age_us,scan_age_us,saturated,peak_ratio,late_us,yaw,trailing_ankle_x,"
         "applied_age_us,send_age_us,packet_seq,dropped,rejected,rx_fault,"
         "cmd_vx,cmd_vy,cmd_wz,cmd_height,estimated_vx,estimated_y,odom_valid,odom_vx,odom_vy,cross_blend,"
         "left_ankle_x,left_sole_z,left_support,left_support_x,left_support_fz,left_pit,left_wall,"
         "right_ankle_x,right_sole_z,right_support,right_support_x,right_support_fz,right_pit,right_wall,"
         "pelvis_tilt_deg,torso_tilt_deg,fail_height,fail_tilt,fail_drop\n";

  latest.stamp = fresh.timestamp_us = opt.async ? G1RealtimeController::now_us() : 0;
  Delay<G1LowState> bus(opt.sensor, fresh);
  Scan startup = latest;
  if (opt.masked_scan) startup.grid.fill(0);
  Delay<Scan> scans(opt.scan, startup);
  ctrl.reset(fresh);
#ifndef G1_REBOUND
  if (opt.async) ctrl.start_policy_thread();
#endif
  const auto start = Clock::now();
  for (int k = 0; k < steps; ++k) {
    const auto deadline = start + std::chrono::microseconds(2000LL * k);
    if (opt.async) std::this_thread::sleep_until(deadline);
    const uint64_t now = opt.async ? G1RealtimeController::now_us() : 2000ULL * k;
    const auto late = opt.async ? std::chrono::duration_cast<std::chrono::microseconds>(
                                      Clock::now() - deadline).count() : 0;
    if (k && (opt.freeze < 0 || k < opt.freeze)) {
      sample_state();
      fresh.timestamp_us = now;
    }
    if (perceptive && k && k % opt.scan_period == 0 && (opt.freeze_scan < 0 || k < opt.freeze_scan)) {
      sample_scan(now);
      latest.stamp = now;
    }
    const auto state = bus.push(fresh);
    const auto scan = scans.push(latest);
    const auto* grid = perceptive ? &scan.grid : nullptr;
    auto cmd = opt.imu_heading ? heading.update(state, demand) : demand;
    if (opt.feedback) cmd = feedback.update(state, demand, cmd, heading.relative_yaw(), grid);
    if (opt.heading_hold && std::abs(cmd.wz) < 1e-4f)
      cmd.wz = std::clamp(static_cast<float>(-1.6 * plant.read_telemetry().yaw), -0.85f, 0.85f);
    G1LowCmd out;
#ifdef G1_REBOUND
    out = ctrl.step_sim_500hz(state, cmd, grid, now, scan.stamp);
#else
    if (opt.async) out = ctrl.step_500hz(state, cmd, grid, scan.stamp);
    else if (!waits.empty()) out = ctrl.step_replay_500hz(state, cmd, grid, now, scan.stamp, waits);
    else out = ctrl.step_sim_500hz(state, cmd, grid, now, scan.stamp);
#endif
    if (trace.is_open()) record(trace, now, state, cmd, scan, ctrl, out);
    // Local simulated emergency override discards in-flight targets. It is not a DDS guarantee.
    const auto rx_now = opt.async ? G1RealtimeController::now_us() : now;
    const auto& rx = transport.push(out, ctrl.action_source_us(), rx_now);
    const auto& applied = rx.cmd;
    if (applied.estop_active) {
      for (int i = 0; i < kNumJoints; ++i) {
        if (applied.kp[i] != 0 || applied.kd[i] != cfg.kd_estop ||
            applied.dq_des[i] != 0 || applied.tau_ff[i] != 0)
          throw std::runtime_error("Invalid simulated damping command");
      }
    }
    plant.write_command(applied, servo_enabled ? &servo : nullptr);
    plant.step_physics();
    if (poses.is_open()) plant.write_pose(poses);
    const auto a = plant.read_telemetry();
    const auto action_age = out.policy_seq ? now - ctrl.action_source_us() : 0;
    csv << a.t << ',' << a.x << ',' << a.y << ',' << a.z_pelvis << ',' << a.z_stance << ','
        << a.h_rel << ',' << a.vx_heading << ',' << a.power_W << ',' << a.survived << ','
        << applied.estop_active << ',' << out.policy_seq << ',' << applied.policy_seq << ','
        << now - state.timestamp_us << ',' << action_age << ',' << (perceptive ? now - scan.stamp : 0)
        << ',' << plant.saturated_joints() << ',' << plant.peak_demand_ratio() << ',' << late << ','
        << a.yaw << ',' << a.trailing_ankle_x << ',' << (applied.policy_seq ? rx_now - rx.source_us : 0)
        << ',' << rx_now - rx.sent_us << ',' << rx.seq << ',' << transport.dropped() << ',' << transport.rejected()
        << ',' << (applied.estop_active && !out.estop_active)
        << ',' << cmd.vx << ',' << cmd.vy << ',' << cmd.wz << ',' << cmd.h_pelvis
        << ',' << feedback.speed() << ',' << feedback.lateral() << ',' << feedback.estimate().valid
        << ',' << feedback.estimate().vx << ',' << feedback.estimate().vy << ',' << feedback.blend()
        << ',' << a.left_ankle_x << ',' << a.left_sole_z << ',' << a.left_support
        << ',' << a.left_support_x << ',' << a.left_support_fz << ',' << a.left_pit << ',' << a.left_wall
        << ',' << a.right_ankle_x << ',' << a.right_sole_z << ',' << a.right_support
        << ',' << a.right_support_x << ',' << a.right_support_fz << ',' << a.right_pit << ',' << a.right_wall
        << ',' << a.pelvis_tilt_deg << ',' << a.torso_tilt_deg
        << ',' << a.fail_height << ',' << a.fail_tilt << ',' << a.fail_drop << '\n';
    if (!a.survived || applied.estop_active) break;
  }
  ctrl.stop_policy_thread();
  csv.close();
  if (trace.is_open()) trace.close();
  if (poses.is_open()) poses.close();
  if (drive_report.is_open()) {
    plant.write_drive_report(drive_report);
    drive_report.close();
  }
  if (servo_report.is_open()) {
    servo.report(servo_report);
    servo_report.close();
  }
  std::cout << "MuJoCo " << mj_versionString() << ", ORT " << runner.ort_version()
            << ", dim=" << runner.input_dim() << ", policy_ticks=" << ctrl.policy_ticks()
            << ", sim_s=" << plant.sim_time_s() << ", link=" << transport.reason() << '\n';
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
