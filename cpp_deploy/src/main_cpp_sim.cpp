#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "g1_realtime_controller.hpp"
#include "mujoco_backend.hpp"

using namespace supermimic;

/**
 * @brief Zero-Python Pure C++20 500Hz Closed-Loop MuJoCo + 50Hz ONNXRuntime Simulator.
 *
 * Executes bit-exact closed-loop Sim2Sim directly in C++20 (linking `libmujoco` + `libonnxruntime`)
 * with zero Python runtime dependency.
 */
int main(int argc, char** argv) {
  if (argc < 10) {
    std::cerr << "Usage: " << argv[0]
              << " <scene.mjb> <policy.onnx> <meta.txt> <duration_s> <vx> <vy> <wz> <h_cmd> <out.csv>\n";
    return 1;
  }

  const std::string scene_path = argv[1];
  const std::string onnx_path = argv[2];
  const std::string meta_path = argv[3];
  const double duration_s = std::stod(argv[4]);
  const float cmd_vx = std::stof(argv[5]);
  const float cmd_vy = std::stof(argv[6]);
  const float cmd_wz = std::stof(argv[7]);
  const float cmd_h = std::stof(argv[8]);
  const std::string out_csv = argv[9];

  const G1ModelMeta meta = MuJoCoBackend::load_meta_file(meta_path);
  MuJoCoBackend sim(scene_path, meta);
  OnnxPolicyRunner runner(onnx_path, 1);

  G1RealtimeController::Config cfg{};
  cfg.default_q = meta.default_jpos;
  cfg.action_scale = meta.action_scale;
  cfg.kp.fill(80.0f);
  cfg.kd.fill(2.5f);
  cfg.torque_limit.fill(88.0f);

  G1LowState st{};
  std::array<float, kHeightScanDim> scan{};
  sim.read_state(st, runner.is_perceptive() ? &scan : nullptr);

  // Term-major 10-step ring buffer matching OnnxG1DeployHarness identically
  std::array<std::array<float, 3>, kHistoryLen> buf_g{};
  std::array<std::array<float, 3>, kHistoryLen> buf_w{};
  std::array<std::array<float, kNumJoints>, kHistoryLen> buf_jp{};
  std::array<std::array<float, kNumJoints>, kHistoryLen> buf_jv{};
  std::array<std::array<float, kNumJoints>, kHistoryLen> buf_a{};
  std::array<float, kNumJoints> last_a{};
  last_a.fill(0.0f);

  for (int t = 0; t < kHistoryLen; ++t) {
    buf_g[t] = st.projected_gravity;
    buf_w[t] = st.imu_ang_vel;
    for (int j = 0; j < kNumJoints; ++j) buf_jp[t][j] = st.q[j] - meta.default_jpos[j];
    buf_jv[t] = st.dq;
    buf_a[t].fill(0.0f);
  }

  std::vector<float> obs(static_cast<size_t>(runner.input_dim()), 0.0f);
  std::array<float, kNumJoints> raw_a{};
  std::array<float, kNumJoints> q_sp{};
  std::vector<double> infer_us;

  std::ofstream csv(out_csv);
  csv << "t,x,y,z_pelvis,z_stance,h_rel,vx_heading,power_W,survived\n";

  const int n_steps = static_cast<int>(std::round(duration_s / 0.02));
  bool survived = true;
  double max_x = 0.0;
  double max_z = 0.0;
  double fall_t = duration_s;

  const auto wall_t0 = std::chrono::steady_clock::now();
  for (int step = 0; step < n_steps; ++step) {
    sim.read_state(st, runner.is_perceptive() ? &scan : nullptr);
    const auto tel_pre = sim.read_telemetry();

    float wz_eff = cmd_wz;
    if (std::abs(wz_eff) < 1e-4f) {
      wz_eff = std::clamp(static_cast<float>(-1.6 * tel_pre.yaw), -0.85f, 0.85f);
    }

    // Roll history ring buffer
    for (int k = 0; k < kHistoryLen - 1; ++k) {
      buf_g[k] = buf_g[k + 1];
      buf_w[k] = buf_w[k + 1];
      buf_jp[k] = buf_jp[k + 1];
      buf_jv[k] = buf_jv[k + 1];
      buf_a[k] = buf_a[k + 1];
    }
    buf_g[kHistoryLen - 1] = st.projected_gravity;
    buf_w[kHistoryLen - 1] = st.imu_ang_vel;
    for (int j = 0; j < kNumJoints; ++j) buf_jp[kHistoryLen - 1][j] = st.q[j] - meta.default_jpos[j];
    buf_jv[kHistoryLen - 1] = st.dq;
    buf_a[kHistoryLen - 1] = last_a;

    // Pack flat term-major observation
    float* p = obs.data();
    for (int k = 0; k < kHistoryLen; ++k) { std::copy(buf_g[k].begin(), buf_g[k].end(), p); p += 3; }
    for (int k = 0; k < kHistoryLen; ++k) { std::copy(buf_w[k].begin(), buf_w[k].end(), p); p += 3; }
    for (int k = 0; k < kHistoryLen; ++k) { std::copy(buf_jp[k].begin(), buf_jp[k].end(), p); p += kNumJoints; }
    for (int k = 0; k < kHistoryLen; ++k) { std::copy(buf_jv[k].begin(), buf_jv[k].end(), p); p += kNumJoints; }
    for (int k = 0; k < kHistoryLen; ++k) { std::copy(buf_a[k].begin(), buf_a[k].end(), p); p += kNumJoints; }
    p[0] = cmd_vx;
    p[1] = cmd_vy;
    p[2] = wz_eff;
    p[3] = cmd_h;
    p += 4;
    if (runner.is_perceptive()) {
      std::copy(scan.begin(), scan.end(), p);
    }

    infer_us.push_back(runner.infer(obs.data(), runner.input_dim(), raw_a.data()));
    last_a = raw_a;
    for (int j = 0; j < kNumJoints; ++j) {
      q_sp[j] = meta.default_jpos[j] + meta.action_scale[j] * raw_a[j];
    }
    sim.write_position_targets(q_sp);

    // 10 substeps @ 500Hz = 20ms (50Hz policy period)
    for (int sub = 0; sub < 10; ++sub) {
      sim.step_physics();
    }

    const auto tel = sim.read_telemetry();
    if (survived) {
      max_x = std::max(max_x, tel.x);
      max_z = std::max(max_z, tel.z_stance);
    }
    if (!tel.survived && survived) {
      survived = false;
      fall_t = tel.t;
    }

    csv << std::fixed << std::setprecision(4)
        << tel.t << "," << tel.x << "," << tel.y << "," << tel.z_pelvis << ","
        << tel.z_stance << "," << tel.h_rel << "," << tel.vx_heading << ","
        << tel.power_W << "," << (survived ? 1 : 0) << "\n";

    if (!survived) break;
  }
  const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
  const auto lat = G1RealtimeController::compute_stats(infer_us);

  std::cout << std::fixed << std::setprecision(3)
            << "[CPP-MUJOCO-SIM] backend=" << sim.backend_name()
            << " dim=" << runner.input_dim()
            << " | survived=" << (survived ? "TRUE" : "FALSE")
            << " | max_x=" << max_x << "m | max_z=" << max_z << "m"
            << " | fall_t=" << fall_t << "s"
            << " | wall=" << wall_s << "s (RTF=" << (fall_t / std::max(wall_s, 1e-6)) << "x)"
            << " | infer_mean=" << (lat.mean_us * 1e-3) << "ms\n";
  return 0;
}
