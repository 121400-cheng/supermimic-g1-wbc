#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "g1_realtime_controller.hpp"

using namespace supermimic;

namespace {

G1RealtimeController::Config make_default_g1_config() {
  G1RealtimeController::Config cfg{};
  cfg.default_q.fill(0.0f);
  cfg.action_scale.fill(0.25f);
  cfg.kp.fill(80.0f);
  cfg.kd.fill(2.5f);
  cfg.torque_limit.fill(88.0f);
  cfg.kd_estop = 4.0f;
  cfg.watchdog_timeout_ms = 60.0;
  cfg.policy_period_ms = 20;
  return cfg;
}

std::string stats_to_json(const LatencyStats& st) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(2)
     << "{\"count\":" << st.count
     << ",\"mean_us\":" << st.mean_us
     << ",\"p50_us\":" << st.p50_us
     << ",\"p95_us\":" << st.p95_us
     << ",\"p99_us\":" << st.p99_us
     << ",\"max_us\":" << st.max_us
     << ",\"std_us\":" << st.std_us
     << ",\"mean_ms\":" << std::setprecision(4) << (st.mean_us * 1e-3)
     << ",\"p99_ms\":" << (st.p99_us * 1e-3) << "}";
  return os.str();
}

int run_parity(const std::string& onnx_path, const std::string& in_bin, const std::string& out_bin) {
  OnnxPolicyRunner runner(onnx_path, 1);
  const int dim = runner.input_dim();

  std::ifstream fin(in_bin, std::ios::binary);
  if (!fin) {
    std::cerr << "Failed to open input binary: " << in_bin << "\n";
    return 1;
  }
  fin.seekg(0, std::ios::end);
  const size_t n_bytes = static_cast<size_t>(fin.tellg());
  fin.seekg(0, std::ios::beg);
  const size_t n_floats = n_bytes / sizeof(float);
  if (n_floats == 0 || (n_floats % static_cast<size_t>(dim)) != 0) {
    std::cerr << "Input binary float count " << n_floats << " is not divisible by dim " << dim << "\n";
    return 1;
  }
  const size_t batch = n_floats / static_cast<size_t>(dim);
  std::vector<float> obs(n_floats);
  fin.read(reinterpret_cast<char*>(obs.data()), static_cast<std::streamsize>(n_bytes));

  std::vector<float> acts(batch * kNumJoints, 0.0f);
  for (size_t i = 0; i < batch; ++i) {
    runner.infer(obs.data() + i * dim, dim, acts.data() + i * kNumJoints);
  }

  std::ofstream fout(out_bin, std::ios::binary);
  fout.write(reinterpret_cast<const char*>(acts.data()),
             static_cast<std::streamsize>(acts.size() * sizeof(float)));
  std::cout << "[PARITY] Ran " << batch << " samples (input_dim=" << dim
            << ", ORT=" << runner.ort_version() << ") -> " << out_bin << "\n";
  return 0;
}

struct ModelBenchResult {
  std::string name;
  std::string path;
  int input_dim{0};
  std::string ort_version;
  LatencyStats infer_stats;
  LatencyStats pd_500hz_stats;
  int pd_ticks{0};
  uint64_t policy_ticks{0};
  bool watchdog_estop_triggered{false};
  double watchdog_trigger_ms{0.0};
};

ModelBenchResult benchmark_model(const std::string& name, const std::string& onnx_path,
                                 int n_warmup, int n_iters, double dual_thread_sec) {
  ModelBenchResult res{};
  res.name = name;
  res.path = onnx_path;

  OnnxPolicyRunner runner(onnx_path, 1);
  res.input_dim = runner.input_dim();
  res.ort_version = runner.ort_version();

  std::vector<float> obs(static_cast<size_t>(res.input_dim), 0.0f);
  // Populate realistic non-zero input
  obs[2] = -1.0f;  // projected gravity z
  obs[930] = 0.70f;
  obs[933] = 0.73f;
  std::array<float, kNumJoints> act{};

  for (int i = 0; i < n_warmup; ++i) {
    runner.infer(obs.data(), res.input_dim, act.data());
  }
  std::vector<double> infer_us;
  infer_us.reserve(static_cast<size_t>(n_iters));
  for (int i = 0; i < n_iters; ++i) {
    obs[930] = 0.50f + 0.0001f * static_cast<float>(i % 1000);
    infer_us.push_back(runner.infer(obs.data(), res.input_dim, act.data()));
  }
  res.infer_stats = G1RealtimeController::compute_stats(infer_us);

  // Dual-thread 500Hz PD + 50Hz Async ONNX stress test + Watchdog E-Stop verification
  auto cfg = make_default_g1_config();
  G1RealtimeController ctrl(runner, cfg);
  G1LowState st{};
  st.projected_gravity = {0.0f, 0.0f, -1.0f};
  Command4D cmd{0.70f, 0.0f, 0.0f, 0.73f};
  std::array<float, kHeightScanDim> scan{};
  scan.fill(0.0f);

  ctrl.reset(st);
  ctrl.start_policy_thread();

  const int total_500hz_ticks = static_cast<int>(dual_thread_sec * 500.0);
  std::vector<double> pd_step_us;
  pd_step_us.reserve(static_cast<size_t>(total_500hz_ticks));

  using clock = std::chrono::steady_clock;
  auto next_tick = clock::now();
  for (int k = 0; k < total_500hz_ticks; ++k) {
    next_tick += std::chrono::milliseconds(2);  // 500Hz
    st.timestamp_us = G1RealtimeController::now_us();
    const auto t0 = clock::now();
    const G1LowCmd low_cmd = ctrl.step_500hz(st, cmd, runner.is_perceptive() ? &scan : nullptr);
    const auto t1 = clock::now();
    if (low_cmd.estop_active) throw std::runtime_error("Controller fault before stall injection");
    pd_step_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    std::this_thread::sleep_until(next_tick);
  }
  res.pd_500hz_stats = G1RealtimeController::compute_stats(pd_step_us);
  res.pd_ticks = total_500hz_ticks;
  res.policy_ticks = ctrl.policy_ticks();

  // Watchdog E-Stop fault-injection test: stall 50Hz policy thread and verify E-Stop latches < 80ms!
  const auto stall_t0 = clock::now();
  ctrl.set_simulate_stall(true);
  for (int k = 0; k < 60; ++k) {  // up to 120ms at 500Hz
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    st.dq.fill(1.0f);
    st.timestamp_us = G1RealtimeController::now_us();
    const G1LowCmd low_cmd = ctrl.step_500hz(st, cmd, runner.is_perceptive() ? &scan : nullptr);
    if (low_cmd.estop_active && low_cmd.kp[0] == 0.0f && low_cmd.kd[0] == cfg.kd_estop) {
      res.watchdog_estop_triggered = true;
      res.watchdog_trigger_ms = std::chrono::duration<double, std::milli>(clock::now() - stall_t0).count();
      break;
    }
  }
  ctrl.stop_policy_thread();

  std::cout << "[BENCH] " << name << " (dim=" << res.input_dim << ", ORT=" << res.ort_version << ")\n"
            << "  50Hz ONNX Infer : mean=" << std::fixed << std::setprecision(3)
            << (res.infer_stats.mean_us * 1e-3) << " ms | p95=" << (res.infer_stats.p95_us * 1e-3)
            << " ms | p99=" << (res.infer_stats.p99_us * 1e-3) << " ms | max="
            << (res.infer_stats.max_us * 1e-3) << " ms (" << res.infer_stats.count << " runs)\n"
            << "  500Hz PD Loop   : mean=" << std::setprecision(2) << res.pd_500hz_stats.mean_us
            << " us | p99=" << res.pd_500hz_stats.p99_us << " us (" << res.pd_ticks
            << " PD ticks, " << res.policy_ticks << " async policy ticks)\n"
            << "  Watchdog E-Stop : triggered=" << (res.watchdog_estop_triggered ? "TRUE" : "FALSE")
            << " in " << std::setprecision(1) << res.watchdog_trigger_ms << " ms (budget 60 ms)\n";
  return res;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 5 && std::string(argv[1]) == "--parity") {
    return run_parity(argv[2], argv[3], argv[4]);
  }

  if (argc < 4 || std::string(argv[1]) != "--bench") {
    std::cerr << "Usage:\n"
              << "  " << argv[0] << " --bench <json_out> <name1:path1> [name2:path2 ...]\n"
              << "  " << argv[0] << " --parity <onnx_path> <in_obs.bin> <out_act.bin>\n";
    return 1;
  }

  const std::string json_out = argv[2];
  std::vector<ModelBenchResult> results;
  for (int i = 3; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto sep = arg.find(':');
    if (sep == std::string::npos) {
      std::cerr << "Expected name:path argument, got: " << arg << "\n";
      return 1;
    }
    results.push_back(benchmark_model(arg.substr(0, sep), arg.substr(sep + 1), 100, 2000, 3.0));
  }

  std::ofstream jf(json_out);
  jf << "{\n  \"cpp_standard\": \"C++20\",\n  \"architecture\": \"500Hz Lock-Free PD + 50Hz Async ONNXRuntime + Watchdog E-Stop\",\n  \"models\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    jf << "    {\n"
       << "      \"name\": \"" << r.name << "\",\n"
       << "      \"input_dim\": " << r.input_dim << ",\n"
       << "      \"ort_version\": \"" << r.ort_version << "\",\n"
       << "      \"onnx_infer_latency\": " << stats_to_json(r.infer_stats) << ",\n"
       << "      \"pd_500hz_step_latency\": " << stats_to_json(r.pd_500hz_stats) << ",\n"
       << "      \"pd_ticks\": " << r.pd_ticks << ",\n"
       << "      \"async_policy_ticks\": " << r.policy_ticks << ",\n"
       << "      \"watchdog_estop_triggered\": " << (r.watchdog_estop_triggered ? "true" : "false") << ",\n"
       << "      \"watchdog_trigger_ms\": " << std::fixed << std::setprecision(2) << r.watchdog_trigger_ms << "\n"
       << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  jf << "  ]\n}\n";
  std::cout << "[SAVED] C++20 benchmark report -> " << json_out << "\n";
  for (const auto& r : results)
    if (!r.watchdog_estop_triggered || r.watchdog_trigger_ms > 80 || r.policy_ticks == 0) return 2;
  return 0;
}
