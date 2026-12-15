#include "g1_realtime_controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>

namespace supermimic {

namespace {
bool supported_input_dim(int64_t n) noexcept {
  return n == kBlindInputDim || n == kPerceptiveInputDim || n == kFusionInputDim;
}

bool is_finite_arr(const float* p, int n) noexcept {
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(p[i])) return false;
  }
  return true;
}

bool finite_state(const G1LowState& s) noexcept {
  return is_finite_arr(s.projected_gravity.data(), 3) &&
         is_finite_arr(s.imu_ang_vel.data(), 3) &&
         is_finite_arr(s.q.data(), kNumJoints) && is_finite_arr(s.dq.data(), kNumJoints);
}
}  // namespace

// ============================================================================
// OnnxPolicyRunner
// ============================================================================

OnnxPolicyRunner::OnnxPolicyRunner(const std::string& onnx_path, int intra_op_threads)
    : OnnxPolicyRunner() {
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

  // Support one observation at a time, including models with a dynamic batch axis.
  size_t inputs = 0;
  check_status(api_->SessionGetInputCount(session_, &inputs), "SessionGetInputCount");
  if (inputs != 1) throw std::runtime_error("Expected one ONNX observation input");
  OrtTypeInfo* type_info = nullptr;
  check_status(api_->SessionGetInputTypeInfo(session_, 0, &type_info), "SessionGetInputTypeInfo");
  const std::unique_ptr<OrtTypeInfo, decltype(api_->ReleaseTypeInfo)> type_guard(
      type_info, api_->ReleaseTypeInfo);
  const OrtTensorTypeAndShapeInfo* tensor_info = nullptr;
  check_status(api_->CastTypeInfoToTensorInfo(type_info, &tensor_info), "CastTypeInfoToTensorInfo");
  if (!tensor_info) throw std::runtime_error("Expected tensor ONNX observation input");
  ONNXTensorElementDataType dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  check_status(api_->GetTensorElementType(tensor_info, &dtype), "GetTensorElementType");
  if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    throw std::runtime_error("Expected float32 ONNX observation input");
  }
  size_t num_dims = 0;
  check_status(api_->GetDimensionsCount(tensor_info, &num_dims), "GetDimensionsCount");
  std::vector<int64_t> dims(num_dims, 1);
  check_status(api_->GetDimensions(tensor_info, dims.data(), num_dims), "GetDimensions");

  if (num_dims != 2 || (dims[0] != 1 && dims[0] != -1) || !supported_input_dim(dims[1])) {
    throw std::runtime_error("Unexpected ONNX input shape; expected [1, 934], [1, 997] or [1, 999]");
  }
  input_dim_ = static_cast<int>(dims[1]);
  if (input_dim_ == kFusionInputDim) validate_fusion_contract();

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

void OnnxPolicyRunner::validate_fusion_contract() {
  OrtAllocator* allocator = nullptr;
  check_status(api_->GetAllocatorWithDefaultOptions(&allocator), "GetAllocatorWithDefaultOptions");
  OrtModelMetadata* metadata = nullptr;
  check_status(api_->SessionGetModelMetadata(session_, &metadata), "SessionGetModelMetadata");
  const std::unique_ptr<OrtModelMetadata, decltype(api_->ReleaseModelMetadata)> metadata_guard(
      metadata, api_->ReleaseModelMetadata);
  char* value = nullptr;
  check_status(api_->ModelMetadataLookupCustomMetadataMap(metadata, allocator, "fusion_contract", &value),
               "ModelMetadataLookupCustomMetadataMap");
  const bool valid = value && std::strcmp(value, "step-edge-v1") == 0;
  if (value) check_status(api_->AllocatorFree(allocator, value), "AllocatorFree");
  if (!valid) throw std::runtime_error("999-input ONNX requires fusion_contract=step-edge-v1");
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

G1RealtimeController::G1RealtimeController(PolicyRunner& runner, const Config& cfg)
    : runner_(runner), cfg_(cfg) {
  if (!supported_input_dim(runner.input_dim())) {
    throw std::invalid_argument("Unsupported controller observation size");
  }
  if (!std::isfinite(cfg.watchdog_timeout_ms) || cfg.watchdog_timeout_ms <= 0 ||
      !std::isfinite(cfg.scan_timeout_ms) || cfg.scan_timeout_ms <= 0 ||
      cfg.policy_period_ms <= 0 || cfg.policy_period_ms % 2 != 0 ||
      !std::isfinite(cfg.kd_estop) || cfg.kd_estop < 0) {
    throw std::invalid_argument("Invalid watchdog, policy period or damping");
  }
  for (int j = 0; j < kNumJoints; ++j) {
    if (!std::isfinite(cfg.default_q[j]) || !std::isfinite(cfg.action_scale[j]) ||
        !std::isfinite(cfg.kp[j]) || !std::isfinite(cfg.kd[j]) ||
        !std::isfinite(cfg.torque_limit[j]) || cfg.torque_limit[j] < 0 ||
        cfg.kp[j] < 0 || cfg.kd[j] < 0) {
      throw std::invalid_argument("Invalid controller joint configuration");
    }
  }
}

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
  if (running_.load()) throw std::logic_error("Stop the policy thread before reset");
  obs_slot_.reset();
  act_slot_.reset();
  mode_ = Mode::Ready;
  policy_signal_.store(0, std::memory_order_relaxed);
  policy_ticks_.store(0, std::memory_order_relaxed);
  simulate_stall_.store(false, std::memory_order_relaxed);
  last_step_us_ = last_scan_us_ = action_source_us_ = action_seq_ = 0;
  last_state_us_ = init_state.timestamp_us;
  tick_500hz_ = 0;
  last_action_.fill(0.0f);
  edge_history_.reset();
  latest_edges_ = EdgeHistory::kUnavailable;

  std::array<float, kNumJoints> jp_rel{};
  for (int j = 0; j < kNumJoints; ++j) {
    jp_rel[j] = init_state.q[j] - cfg_.default_q[j];
  }
  const bool valid = finite_state(init_state) && is_finite_arr(jp_rel.data(), kNumJoints);
  estop_active_.store(!valid, std::memory_order_relaxed);
  last_good_q_ = valid ? init_state.q : cfg_.default_q;
  if (!valid) jp_rel.fill(0.0f);
  const G1LowState initial = valid ? init_state : G1LowState{};
  for (int t = 0; t < kHistoryLen; ++t) {
    hist_g_[t] = initial.projected_gravity;
    hist_w_[t] = initial.imu_ang_vel;
    hist_jp_[t] = jp_rel;
    hist_jv_[t] = initial.dq;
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
    if (runner_.input_dim() == kFusionInputDim) {
      std::copy(latest_edges_.begin(), latest_edges_.end(), out_obs + kPerceptiveInputDim);
    }
  }
}

void G1RealtimeController::start_policy_thread() {
  if (running_.load()) return;
  if (mode_ != Mode::Ready || is_estop_active()) {
    throw std::logic_error("Reset with a valid state before starting the policy thread");
  }
  running_.store(true);
  try {
    policy_thread_ = std::thread(&G1RealtimeController::policy_thread_loop, this);
    mode_ = Mode::Async;
  } catch (...) {
    running_.store(false);
    throw;
  }
}

void G1RealtimeController::stop_policy_thread() {
  if (!running_.exchange(false)) return;
  signal_policy();
  if (policy_thread_.joinable()) {
    policy_thread_.join();
  }
  mode_ = Mode::Uninitialized;
}

bool G1RealtimeController::expired(uint64_t now, uint64_t stamp) const noexcept {
  return stamp > now || static_cast<double>(now - stamp) > cfg_.watchdog_timeout_ms * 1000.0;
}

PolicyActionPacket G1RealtimeController::infer_policy(const PolicyObsPacket& obs, Mode mode,
                                                       uint64_t sim_us) noexcept {
  PolicyActionPacket result{};
  result.source_stamp_us = obs.stamp_us;
  try {
    result.infer_latency_us = runner_.infer(obs.obs.data(), obs.active_dim, result.raw_action.data());
    result.infer_done_us = mode == Mode::Async ? now_us() : sim_us;
    result.valid = !expired(result.infer_done_us, obs.stamp_us) &&
                   is_finite_arr(result.raw_action.data(), kNumJoints);
  } catch (...) {
    result.valid = false;
  }
  if (result.valid) {
    policy_ticks_.fetch_add(1, std::memory_order_relaxed);
  } else {
    // Latch here too. A later publication must never hide a failed inference.
    estop_active_.store(true, std::memory_order_relaxed);
  }
  return result;
}

void G1RealtimeController::signal_policy() noexcept {
  policy_signal_.fetch_add(1, std::memory_order_release);
  policy_signal_.notify_one();
}

void G1RealtimeController::policy_thread_loop() {
  // The control thread sets the policy cadence. A separate periodic sleep would add
  // up to one full policy period of phase-dependent latency before inference.
  uint32_t seen = 0;
  PolicyObsPacket obs{};
  uint64_t processed = 0;
  for (;;) {
    policy_signal_.wait(seen, std::memory_order_acquire);
    seen = policy_signal_.load(std::memory_order_acquire);
    if (!running_.load(std::memory_order_acquire)) break;
    if (!simulate_stall_.load(std::memory_order_relaxed) && !is_estop_active()) {
      uint64_t seq = 0;
      if (obs_slot_.read(obs, &seq) && seq != processed) {
        processed = seq;
        act_slot_.write(infer_policy(obs, Mode::Async, 0));
      }
    }
  }
}

G1LowCmd G1RealtimeController::step_500hz(
    const G1LowState& state, const Command4D& cmd,
    const std::array<float, kHeightScanDim>* height_scan,
    std::optional<uint64_t> scan_stamp_us) noexcept {
  return step_impl(state, cmd, height_scan, Mode::Async, 0, scan_stamp_us);
}

G1LowCmd G1RealtimeController::step_sim_500hz(
    const G1LowState& state, const Command4D& cmd,
    const std::array<float, kHeightScanDim>* height_scan, uint64_t sim_us,
    std::optional<uint64_t> scan_stamp_us) noexcept {
  if (mode_ == Mode::Ready) mode_ = Mode::Simulation;
  return step_impl(state, cmd, height_scan, Mode::Simulation, sim_us, scan_stamp_us);
}

G1LowCmd G1RealtimeController::step_replay_500hz(
    const G1LowState& state, const Command4D& cmd,
    const std::array<float, kHeightScanDim>* height_scan, uint64_t sim_us,
    std::optional<uint64_t> scan_stamp_us, std::span<const int> waits) noexcept {
  if (mode_ == Mode::Ready) mode_ = Mode::Replay;
  return step_impl(state, cmd, height_scan, Mode::Replay, sim_us, scan_stamp_us, waits);
}

G1LowCmd G1RealtimeController::step_impl(
    const G1LowState& state, const Command4D& cmd,
    const std::array<float, kHeightScanDim>* height_scan, Mode mode, uint64_t sim_us,
    std::optional<uint64_t> scan_stamp_us, std::span<const int> waits) noexcept {
  if (mode_ != mode) return fault_command(state, false);
  const uint64_t period = cfg_.policy_period_ms / 2;
  const auto index = tick_500hz_ / period;
  if (mode == Mode::Replay && (index >= waits.size() || waits[index] < 1 ||
      static_cast<uint64_t>(waits[index]) >= period)) return fault_command(state, false);

  // Sample the clock *after* reading the mailbox to avoid racing a newer completion time.
  PolicyActionPacket pending{};
  uint64_t pending_seq = 0;
  const bool release = mode == Mode::Replay && tick_500hz_ % period == static_cast<uint64_t>(waits[index]);
  const bool have_action = (mode == Mode::Async || release) && act_slot_.read(pending, &pending_seq);
  if (release && (!have_action || pending_seq != index + 1)) return fault_command(state, false);
  const uint64_t now = mode == Mode::Async ? now_us() : sim_us;
  const bool state_valid = now >= last_step_us_ && state.timestamp_us >= last_state_us_ &&
                           !expired(now, state.timestamp_us) && finite_state(state);
  if (state_valid) last_good_q_ = state.q;
  const bool sample = tick_500hz_ % period == 0;
  const bool scan_ok = !runner_.is_perceptive() ||
                       (height_scan ? is_finite_arr(height_scan->data(), kHeightScanDim) : !sample);
  if (runner_.is_perceptive() && scan_stamp_us) {
    const auto stamp = *scan_stamp_us;
    if (stamp < last_scan_us_ || stamp > now ||
        static_cast<double>(now - stamp) > cfg_.scan_timeout_ms * 1000.0) {
      return fault_command(state, state_valid);
    }
    last_scan_us_ = stamp;
  }
  if (is_estop_active() || !state_valid || !scan_ok ||
      !std::isfinite(cmd.vx) || !std::isfinite(cmd.vy) ||
      !std::isfinite(cmd.wz) || !std::isfinite(cmd.h_pelvis) ||
      (tick_500hz_ && expired(now, last_step_us_))) {
    return fault_command(state, state_valid);
  }

  if (!tick_500hz_) action_source_us_ = now;  // One watchdog interval for the first response.
  last_step_us_ = now;
  last_state_us_ = state.timestamp_us;
  if (have_action && pending_seq != action_seq_) {
    if (!pending.valid || expired(now, pending.infer_done_us) || expired(now, pending.source_stamp_us)) {
      return fault_command(state, true);
    }
    action_source_us_ = pending.source_stamp_us;
    action_seq_ = pending_seq;
    last_action_ = pending.raw_action;
  }
  // A newly completed inference on old observations cannot extend the deadline.
  if (expired(now, action_source_us_)) return fault_command(state, true);

  // A delayed sensor FIFO can repeat a frame. Advance at the policy cadence while
  // preserving its original timestamp for the watchdog.
  if (sample) {
    push_history(state, last_action_);
    PolicyObsPacket obs{};
    obs.active_dim = runner_.input_dim();
    obs.stamp_us = state.timestamp_us;
    if (obs.active_dim == kFusionInputDim) {
      // Sample before async publication. Worker latency must not change the edge history.
      latest_edges_ = edge_history_.update(height_scan->data(), cmd.vx, now, scan_stamp_us);
    }
    pack_observation(state, cmd, height_scan, obs.obs.data());
    if (!is_finite_arr(obs.obs.data(), obs.active_dim)) return fault_command(state, true);

    if (mode == Mode::Async) {
      obs_slot_.write(obs);
      signal_policy();
    } else if (!simulate_stall_.load(std::memory_order_relaxed)) {
      const auto action = infer_policy(obs, mode, now);
      if (!action.valid) return fault_command(state, true);
      if (mode == Mode::Replay) {
        // Hold the previously adopted target until this observation's measured
        // release tick. Keep the observation timestamp for the watchdog.
        act_slot_.write(action);
      } else {
        last_action_ = action.raw_action;
        action_source_us_ = action.source_stamp_us;
        ++action_seq_;
      }
    }
  }
  ++tick_500hz_;

  G1LowCmd out{};
  out.policy_seq = action_seq_;
  for (int j = 0; j < kNumJoints; ++j) {
    const float q_sp = cfg_.default_q[j] + cfg_.action_scale[j] * last_action_[j];
    const float tau = cfg_.kp[j] * (q_sp - state.q[j]) - cfg_.kd[j] * state.dq[j];
    if (!std::isfinite(q_sp) || !std::isfinite(tau)) return fault_command(state, true);
    out.q_des[j] = q_sp;
    out.kp[j] = cfg_.kp[j];
    out.kd[j] = cfg_.kd[j];
    out.tau_total[j] = std::clamp(tau, -cfg_.torque_limit[j], cfg_.torque_limit[j]);
  }
  return out;
}

G1LowCmd G1RealtimeController::fault_command(const G1LowState& state, bool state_valid) noexcept {
  estop_active_.store(true, std::memory_order_relaxed);
  G1LowCmd out{};
  out.estop_active = true;
  out.policy_seq = action_seq_;
  out.q_des = last_good_q_;
  out.kd.fill(cfg_.kd_estop);
  if (state_valid) {
    for (int j = 0; j < kNumJoints; ++j) {
      out.tau_total[j] = std::clamp(-cfg_.kd_estop * state.dq[j],
                                    -cfg_.torque_limit[j], cfg_.torque_limit[j]);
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
