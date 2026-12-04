#include "g1_realtime_controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace supermimic {

namespace {
bool is_finite_arr(const float* p, int n) noexcept {
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(p[i])) return false;
  }
  return true;
}
}  // namespace

// ============================================================================
// OnnxPolicyRunner
// ============================================================================

OnnxPolicyRunner::OnnxPolicyRunner(const std::string& onnx_path, int intra_op_threads) {
  const OrtApiBase* base = OrtGetApiBase();
  if (!base) {
    throw std::runtime_error("OrtGetApiBase() returned null");
  }
  ort_version_ = base->GetVersionString();
  api_ = base->GetApi(ORT_API_VERSION);
  if (!api_) {
    throw std::runtime_error("OrtGetApiBase()->GetApi(17) returned null");
  }

  check_status(api_->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "g1_realtime_wbc", &env_), "CreateEnv");
  check_status(api_->CreateSessionOptions(&opts_), "CreateSessionOptions");
  check_status(api_->SetIntraOpNumThreads(opts_, intra_op_threads), "SetIntraOpNumThreads");
  check_status(api_->SetInterOpNumThreads(opts_, 1), "SetInterOpNumThreads");
  check_status(api_->SetSessionGraphOptimizationLevel(opts_, ORT_ENABLE_ALL), "SetGraphOpt");
  check_status(api_->CreateSession(env_, onnx_path.c_str(), opts_, &session_), "CreateSession");

  // Introspect input dimension ([1, 934] blind vs [1, 997] perceptive)
  OrtTypeInfo* type_info = nullptr;
  check_status(api_->SessionGetInputTypeInfo(session_, 0, &type_info), "SessionGetInputTypeInfo");
  const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
  check_status(api_->CastTypeInfoToTensorInfo(type_info, &tensor_info), "CastTypeInfoToTensorInfo");
  size_t num_dims = 0;
  check_status(api_->GetDimensionsCount(tensor_info, &num_dims), "GetDimensionsCount");
  std::vector<int64_t> dims(num_dims, 1);
  check_status(api_->GetDimensions(tensor_info, dims.data(), num_dims), "GetDimensions");
  api_->ReleaseTypeInfo(type_info);

  if (num_dims != 2 || (dims[1] != kBlindInputDim && dims[1] != kPerceptiveInputDim)) {
    throw std::runtime_error("Unexpected ONNX input shape; expected [1, 934] or [1, 997]");
  }
  input_dim_ = static_cast<int>(dims[1]);

  // Pre-allocate zero-copy input & output OrtValues for zero-allocation hot-path inference
  in_buf_.assign(static_cast<size_t>(input_dim_), 0.0f);
  out_buf_.assign(kNumJoints, 0.0f);

  check_status(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_),
               "CreateCpuMemoryInfo");
  const int64_t in_shape[2] = {1, static_cast<int64_t>(input_dim_)};
  const int64_t out_shape[2] = {1, static_cast<int64_t>(kNumJoints)};
  check_status(api_->CreateTensorWithDataAsOrtValue(
                   mem_info_, in_buf_.data(), in_buf_.size() * sizeof(float), in_shape, 2,
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_tensor_),
               "CreateInputTensor");
  check_status(api_->CreateTensorWithDataAsOrtValue(
                   mem_info_, out_buf_.data(), out_buf_.size() * sizeof(float), out_shape, 2,
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &output_tensor_),
               "CreateOutputTensor");
}

OnnxPolicyRunner::~OnnxPolicyRunner() {
  if (api_) {
    if (output_tensor_) api_->ReleaseValue(output_tensor_);
    if (input_tensor_) api_->ReleaseValue(input_tensor_);
    if (mem_info_) api_->ReleaseMemoryInfo(mem_info_);
    if (session_) api_->ReleaseSession(session_);
    if (opts_) api_->ReleaseSessionOptions(opts_);
    if (env_) api_->ReleaseEnv(env_);
  }
}

void OnnxPolicyRunner::check_status(OrtStatus* status, const char* where) {
  if (status != nullptr) {
    const std::string msg = api_->GetErrorMessage(status);
    api_->ReleaseStatus(status);
    throw std::runtime_error(std::string("ONNXRuntime error in ") + where + ": " + msg);
  }
}

double OnnxPolicyRunner::infer(const float* obs_data, int obs_len, float* action_out) {
  if (obs_len != input_dim_) {
    throw std::invalid_argument("Observation dimension mismatch");
  }
  std::memcpy(in_buf_.data(), obs_data, static_cast<size_t>(input_dim_) * sizeof(float));

  static constexpr const char* kInputNames[1] = {"obs"};
  static constexpr const char* kOutputNames[1] = {"actions"};
  const OrtValue* inputs[1] = {input_tensor_};
  OrtValue* outputs[1] = {output_tensor_};

  const auto t0 = std::chrono::steady_clock::now();
  OrtStatus* st = api_->Run(session_, nullptr, kInputNames, inputs, 1, kOutputNames, 1, outputs);
  const auto t1 = std::chrono::steady_clock::now();
  check_status(st, "Run");

  std::memcpy(action_out, out_buf_.data(), kNumJoints * sizeof(float));
  return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

// ============================================================================
// G1RealtimeController
// ============================================================================

G1RealtimeController::G1RealtimeController(OnnxPolicyRunner& runner, const Config& cfg)
    : runner_(runner), cfg_(cfg) {}

G1RealtimeController::~G1RealtimeController() {
  stop_policy_thread();
}

uint64_t G1RealtimeController::now_us() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

void G1RealtimeController::reset(const G1LowState& init_state) {
  estop_active_.store(false, std::memory_order_relaxed);
  simulate_stall_.store(false, std::memory_order_relaxed);
  tick_500hz_ = 0;
  last_action_.fill(0.0f);

  std::array<float, kNumJoints> jp_rel{};
  for (int j = 0; j < kNumJoints; ++j) {
    jp_rel[j] = init_state.q[j] - cfg_.default_q[j];
  }
  for (int t = 0; t < kHistoryLen; ++t) {
    hist_g_[t] = init_state.projected_gravity;
    hist_w_[t] = init_state.imu_ang_vel;
    hist_jp_[t] = jp_rel;
    hist_jv_[t] = init_state.dq;
    hist_a_[t].fill(0.0f);
  }
}

void G1RealtimeController::push_history(const G1LowState& state,
                                        const std::array<float, kNumJoints>& last_a) noexcept {
  for (int t = 0; t < kHistoryLen - 1; ++t) {
    hist_g_[t] = hist_g_[t + 1];
    hist_w_[t] = hist_w_[t + 1];
    hist_jp_[t] = hist_jp_[t + 1];
    hist_jv_[t] = hist_jv_[t + 1];
    hist_a_[t] = hist_a_[t + 1];
  }
  hist_g_[kHistoryLen - 1] = state.projected_gravity;
  hist_w_[kHistoryLen - 1] = state.imu_ang_vel;
  for (int j = 0; j < kNumJoints; ++j) {
    hist_jp_[kHistoryLen - 1][j] = state.q[j] - cfg_.default_q[j];
  }
  hist_jv_[kHistoryLen - 1] = state.dq;
  hist_a_[kHistoryLen - 1] = last_a;
}

void G1RealtimeController::pack_observation(
    const G1LowState& /*state*/, const Command4D& cmd,
    const std::array<float, kHeightScanDim>* height_scan, float* out_obs) const noexcept {
  float* p = out_obs;
  // Exact term-major layout matching OnnxG1DeployHarness: [g(30), w(30), jp(290), jv(290), a(290)]
  for (int t = 0; t < kHistoryLen; ++t) {
    std::memcpy(p, hist_g_[t].data(), 3 * sizeof(float));
    p += 3;
  }
  for (int t = 0; t < kHistoryLen; ++t) {
    std::memcpy(p, hist_w_[t].data(), 3 * sizeof(float));
    p += 3;
  }
  for (int t = 0; t < kHistoryLen; ++t) {
    std::memcpy(p, hist_jp_[t].data(), kNumJoints * sizeof(float));
    p += kNumJoints;
  }
  for (int t = 0; t < kHistoryLen; ++t) {
    std::memcpy(p, hist_jv_[t].data(), kNumJoints * sizeof(float));
    p += kNumJoints;
  }
  for (int t = 0; t < kHistoryLen; ++t) {
    std::memcpy(p, hist_a_[t].data(), kNumJoints * sizeof(float));
    p += kNumJoints;
  }
  p[0] = cmd.vx;
  p[1] = cmd.vy;
  p[2] = cmd.wz;
  p[3] = cmd.h_pelvis;
  p += 4;

  if (runner_.is_perceptive()) {
    if (height_scan != nullptr) {
      std::memcpy(p, height_scan->data(), kHeightScanDim * sizeof(float));
    } else {
      std::memset(p, 0, kHeightScanDim * sizeof(float));
    }
  }
}

void G1RealtimeController::start_policy_thread() {
  if (running_.exchange(true)) return;
  policy_ticks_.store(0, std::memory_order_relaxed);
  policy_thread_ = std::thread(&G1RealtimeController::policy_thread_loop, this);
}

void G1RealtimeController::stop_policy_thread() {
  if (!running_.exchange(false)) return;
  if (policy_thread_.joinable()) {
    policy_thread_.join();
  }
}

void G1RealtimeController::policy_thread_loop() {
  using clock = std::chrono::steady_clock;
  const auto period = std::chrono::milliseconds(cfg_.policy_period_ms);
  auto next_wake = clock::now();

  PolicyObsPacket obs_pkt{};
  PolicyActionPacket act_pkt{};

  while (running_.load(std::memory_order_relaxed)) {
    next_wake += period;

    if (!simulate_stall_.load(std::memory_order_relaxed)) {
      if (obs_slot_.read(obs_pkt)) {
        try {
          const double lat_us =
              runner_.infer(obs_pkt.obs.data(), obs_pkt.active_dim, act_pkt.raw_action.data());
          act_pkt.infer_done_us = now_us();
          act_pkt.infer_latency_us = lat_us;
          act_pkt.valid = is_finite_arr(act_pkt.raw_action.data(), kNumJoints);
          act_slot_.write(act_pkt);
          policy_ticks_.fetch_add(1u, std::memory_order_relaxed);
        } catch (...) {
          act_pkt.valid = false;
          act_slot_.write(act_pkt);
        }
      }
    }
    std::this_thread::sleep_until(next_wake);
  }
}

G1LowCmd G1RealtimeController::step_500hz(
    const G1LowState& state, const Command4D& cmd,
    const std::array<float, kHeightScanDim>* height_scan) noexcept {
  const uint64_t t_now = now_us();

  // 1. Sensor NaN / Inf guard
  bool fault = !is_finite_arr(state.projected_gravity.data(), 3) ||
               !is_finite_arr(state.imu_ang_vel.data(), 3) ||
               !is_finite_arr(state.q.data(), kNumJoints) ||
               !is_finite_arr(state.dq.data(), kNumJoints);

  // 2. Read latest policy action (lock-free) and check watchdog heartbeat
  PolicyActionPacket latest_act{};
  uint64_t act_seq = 0;
  const bool has_act = act_slot_.read(latest_act, &act_seq);

  if (has_act) {
    const double age_ms = static_cast<double>(t_now - latest_act.infer_done_us) * 1e-3;
    if (!latest_act.valid || age_ms > cfg_.watchdog_timeout_ms) {
      fault = true;
    } else {
      last_action_ = latest_act.raw_action;
    }
  } else if (tick_500hz_ > static_cast<uint64_t>(cfg_.watchdog_timeout_ms / 2.0)) {
    // Policy failed to produce initial heartbeat within watchdog budget
    fault = true;
  }

  // 3. Every 10 ticks (50Hz), push history and publish fresh observation to policy thread
  if ((tick_500hz_ % 10u) == 0u && !fault) {
    push_history(state, last_action_);
    PolicyObsPacket obs_pkt{};
    obs_pkt.active_dim = runner_.input_dim();
    obs_pkt.stamp_us = t_now;
    pack_observation(state, cmd, height_scan, obs_pkt.obs.data());
    obs_slot_.write(obs_pkt);
  }
  ++tick_500hz_;

  // 4. Latch Safe Damping E-Stop on any fault
  if (fault) {
    estop_active_.store(true, std::memory_order_relaxed);
  }
  const bool estop = estop_active_.load(std::memory_order_relaxed);

  // 5. Compute 500Hz joint-level PD command
  G1LowCmd out{};
  out.estop_active = estop;
  out.policy_seq = act_seq;

  for (int j = 0; j < kNumJoints; ++j) {
    if (estop) {
      out.q_des[j] = state.q[j];
      out.dq_des[j] = 0.0f;
      out.kp[j] = 0.0f;
      out.kd[j] = cfg_.kd_estop;
      out.tau_ff[j] = 0.0f;
      out.tau_total[j] = std::clamp(-cfg_.kd_estop * state.dq[j], -cfg_.torque_limit[j], cfg_.torque_limit[j]);
    } else {
      const float q_sp = cfg_.default_q[j] + cfg_.action_scale[j] * last_action_[j];
      out.q_des[j] = q_sp;
      out.dq_des[j] = 0.0f;
      out.kp[j] = cfg_.kp[j];
      out.kd[j] = cfg_.kd[j];
      out.tau_ff[j] = 0.0f;
      const float tau = cfg_.kp[j] * (q_sp - state.q[j]) - cfg_.kd[j] * state.dq[j];
      out.tau_total[j] = std::clamp(tau, -cfg_.torque_limit[j], cfg_.torque_limit[j]);
    }
  }
  return out;
}

LatencyStats G1RealtimeController::compute_stats(const std::vector<double>& samples_us) {
  LatencyStats st{};
  if (samples_us.empty()) return st;
  std::vector<double> sorted = samples_us;
  std::sort(sorted.begin(), sorted.end());
  const size_t n = sorted.size();
  st.count = static_cast<int>(n);
  st.mean_us = std::accumulate(sorted.begin(), sorted.end(), 0.0) / static_cast<double>(n);
  st.p50_us = sorted[static_cast<size_t>(0.50 * (n - 1))];
  st.p95_us = sorted[static_cast<size_t>(0.95 * (n - 1))];
  st.p99_us = sorted[static_cast<size_t>(0.99 * (n - 1))];
  st.max_us = sorted.back();
  double var = 0.0;
  for (double v : sorted) {
    const double d = v - st.mean_us;
    var += d * d;
  }
  st.std_us = std::sqrt(var / static_cast<double>(n));
  return st;
}

}  // namespace supermimic
