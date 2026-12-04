#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "lock_free_double_buffer.hpp"
#include "ort_c_api_min.h"

namespace supermimic {

static constexpr int kNumJoints = 29;
static constexpr int kHistoryLen = 10;
static constexpr int kObsPerStep = 93;       // 3 (grav) + 3 (ang_vel) + 29 (q) + 29 (dq) + 29 (last_a)
static constexpr int kHistFlatDim = 930;     // 10 * 93 (term-major)
static constexpr int kCmd4dDim = 4;          // [vx, vy, wz, h_pelvis]
static constexpr int kHeightScanDim = 63;    // 7 x 9 yaw-aligned LiDAR grid
static constexpr int kBlindInputDim = kHistFlatDim + kCmd4dDim;                   // 934
static constexpr int kPerceptiveInputDim = kHistFlatDim + kCmd4dDim + kHeightScanDim;  // 997

/**
 * @brief Unitree SDK2-compatible 29-DoF G1 LowState snapshot (500Hz sensor input).
 */
struct G1LowState {
  std::array<float, 3> projected_gravity{0.0f, 0.0f, -1.0f};
  std::array<float, 3> imu_ang_vel{0.0f, 0.0f, 0.0f};
  std::array<float, kNumJoints> q{};
  std::array<float, kNumJoints> dq{};
  uint64_t timestamp_us{0};
};

/**
 * @brief Unitree SDK2-compatible 29-DoF G1 LowCmd output (500Hz actuator command).
 */
struct G1LowCmd {
  std::array<float, kNumJoints> q_des{};
  std::array<float, kNumJoints> dq_des{};
  std::array<float, kNumJoints> kp{};
  std::array<float, kNumJoints> kd{};
  std::array<float, kNumJoints> tau_ff{};
  std::array<float, kNumJoints> tau_total{};
  bool estop_active{false};
  uint64_t policy_seq{0};
};

struct Command4D {
  float vx{0.0f};
  float vy{0.0f};
  float wz{0.0f};
  float h_pelvis{0.73f};
};

struct PolicyActionPacket {
  std::array<float, kNumJoints> raw_action{};
  uint64_t infer_done_us{0};
  double infer_latency_us{0.0};
  bool valid{false};
};

struct PolicyObsPacket {
  std::array<float, kPerceptiveInputDim> obs{};
  int active_dim{kBlindInputDim};
  uint64_t stamp_us{0};
};

struct LatencyStats {
  int count{0};
  double mean_us{0.0};
  double p50_us{0.0};
  double p95_us{0.0};
  double p99_us{0.0};
  double max_us{0.0};
  double std_us{0.0};
};

/**
 * @brief Zero-allocation ONNX Runtime C API runner supporting both 934-dim Blind
 *        and 997-dim Perceptive Height-Scan G1 WBC ONNX graphs.
 */
class OnnxPolicyRunner {
 public:
  OnnxPolicyRunner(const std::string& onnx_path, int intra_op_threads = 1);
  ~OnnxPolicyRunner();

  OnnxPolicyRunner(const OnnxPolicyRunner&) = delete;
  OnnxPolicyRunner& operator=(const OnnxPolicyRunner&) = delete;

  int input_dim() const noexcept { return input_dim_; }
  bool is_perceptive() const noexcept { return input_dim_ == kPerceptiveInputDim; }
  const std::string& ort_version() const noexcept { return ort_version_; }

  /**
   * @brief Execute single-sample inference with zero heap allocation on the hot path.
   * @return Inference wall-clock latency in microseconds.
   */
  double infer(const float* obs_data, int obs_len, float* action_out);

 private:
  void check_status(OrtStatus* status, const char* where);

  const OrtApi* api_{nullptr};
  OrtEnv* env_{nullptr};
  OrtSessionOptions* opts_{nullptr};
  OrtSession* session_{nullptr};
  OrtMemoryInfo* mem_info_{nullptr};
  OrtValue* input_tensor_{nullptr};
  OrtValue* output_tensor_{nullptr};

  int input_dim_{kBlindInputDim};
  std::string ort_version_;
  std::vector<float> in_buf_;
  std::vector<float> out_buf_;
};

/**
 * @brief Production 500Hz PD + 50Hz Lock-Free Async ONNX Real-Time Controller.
 *
 * Features:
 * - Zero-mutex SPSC LockFreeLatestSlot<T> exchange between 500Hz PD loop and 50Hz policy thread
 * - Term-major 10-step ring buffer matching `Loco4DDeployOnnx` / `PerceptiveDeployOnnx` bit-for-bit
 * - Hardware Watchdog: auto-engages Safe Damping E-Stop (`kp=0, kd=kd_estop`) if policy heartbeat
 *   exceeds `watchdog_timeout_ms` or if NaN/Inf is detected in sensors or actions.
 */
class G1RealtimeController {
 public:
  struct Config {
    std::array<float, kNumJoints> default_q{};
    std::array<float, kNumJoints> action_scale{};
    std::array<float, kNumJoints> kp{};
    std::array<float, kNumJoints> kd{};
    std::array<float, kNumJoints> torque_limit{};
    float kd_estop{4.0f};
    double watchdog_timeout_ms{60.0};
    int policy_period_ms{20};  // 50Hz
  };

  G1RealtimeController(OnnxPolicyRunner& runner, const Config& cfg);
  ~G1RealtimeController();

  void reset(const G1LowState& init_state);

  // Start / stop the asynchronous 50Hz ONNX policy inference thread
  void start_policy_thread();
  void stop_policy_thread();

  // Inject an artificial policy stall (for deterministic watchdog E-Stop verification)
  void set_simulate_stall(bool stall) noexcept { simulate_stall_.store(stall, std::memory_order_relaxed); }

  // 500Hz real-time step (lock-free, zero heap allocation)
  G1LowCmd step_500hz(const G1LowState& state, const Command4D& cmd,
                      const std::array<float, kHeightScanDim>* height_scan = nullptr) noexcept;

  // Build exact term-major observation vector (exposed for bit-exact parity testing)
  void pack_observation(const G1LowState& state, const Command4D& cmd,
                        const std::array<float, kHeightScanDim>* height_scan,
                        float* out_obs) const noexcept;

  bool is_estop_active() const noexcept { return estop_active_.load(std::memory_order_relaxed); }
  uint64_t policy_ticks() const noexcept { return policy_ticks_.load(std::memory_order_relaxed); }

  static LatencyStats compute_stats(const std::vector<double>& samples_us);
  static uint64_t now_us() noexcept;

 private:
  void policy_thread_loop();
  void push_history(const G1LowState& state, const std::array<float, kNumJoints>& last_a) noexcept;

  OnnxPolicyRunner& runner_;
  Config cfg_;

  // Term-major 10-step history ring buffers (zero heap allocation)
  std::array<std::array<float, 3>, kHistoryLen> hist_g_{};
  std::array<std::array<float, 3>, kHistoryLen> hist_w_{};
  std::array<std::array<float, kNumJoints>, kHistoryLen> hist_jp_{};
  std::array<std::array<float, kNumJoints>, kHistoryLen> hist_jv_{};
  std::array<std::array<float, kNumJoints>, kHistoryLen> hist_a_{};
  std::array<float, kNumJoints> last_action_{};
  uint64_t tick_500hz_{0};

  LockFreeLatestSlot<PolicyObsPacket> obs_slot_;
  LockFreeLatestSlot<PolicyActionPacket> act_slot_;

  std::atomic<bool> running_{false};
  std::atomic<bool> simulate_stall_{false};
  std::atomic<bool> estop_active_{false};
  std::atomic<uint64_t> policy_ticks_{0};
  std::thread policy_thread_;
};

}  // namespace supermimic
