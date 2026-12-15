#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "edge_history.hpp"
#include "lock_free_double_buffer.hpp"
#include "ort_c_api_min.h"

namespace supermimic {

static constexpr int kNumJoints = 29;
static constexpr int kHistoryLen = 10;
static constexpr int kObsPerStep = 93;       // 3 (grav) + 3 (ang_vel) + 29 (q) + 29 (dq) + 29 (last_a)
static constexpr int kHistFlatDim = 930;     // 10 * 93 (term-major)
static constexpr int kCmd4dDim = 4;          // [vx, vy, wz, h_pelvis]
static constexpr int kHeightScanDim = 63;    // 7 x 9 yaw-aligned height grid
static constexpr int kBlindInputDim = kHistFlatDim + kCmd4dDim;                   // 934
static constexpr int kPerceptiveInputDim = kHistFlatDim + kCmd4dDim + kHeightScanDim;  // 997
static constexpr int kFusionInputDim = kPerceptiveInputDim + 2;  // 999, append [near, far]

/**
 * @brief Internal 29-joint snapshot in policy order, not a serialized SDK2 message.
 */
struct G1LowState {
  std::array<float, 3> projected_gravity{0.0f, 0.0f, -1.0f};
  std::array<float, 3> imu_ang_vel{0.0f, 0.0f, 0.0f};
  std::array<float, kNumJoints> q{};
  std::array<float, kNumJoints> dq{};
  uint64_t timestamp_us{0};
};

/**
 * @brief Internal targets in policy order. tau_total is diagnostic, never feedforward.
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
  uint64_t source_stamp_us{0};
  uint64_t infer_done_us{0};
  double infer_latency_us{0.0};
  bool valid{false};
};

struct PolicyObsPacket {
  std::array<float, kFusionInputDim> obs{};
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

// A controller exclusively owns access to its runner during a rollout.
class PolicyRunner {
 public:
  virtual ~PolicyRunner() = default;
  virtual int input_dim() const noexcept = 0;
  bool is_perceptive() const noexcept {
    const int dim = input_dim();
    return dim == kPerceptiveInputDim || dim == kFusionInputDim;
  }
  virtual double infer(const float* obs_data, int obs_len, float* action_out) = 0;
};

class OnnxPolicyRunner final : public PolicyRunner {
 public:
  OnnxPolicyRunner(const std::string& onnx_path, int intra_op_threads = 1);
  ~OnnxPolicyRunner() override;

  OnnxPolicyRunner(const OnnxPolicyRunner&) = delete;
  OnnxPolicyRunner& operator=(const OnnxPolicyRunner&) = delete;

  int input_dim() const noexcept override { return input_dim_; }
  const std::string& ort_version() const noexcept { return ort_version_; }

  /**
   * @brief Execute single-sample inference with preallocated input and output tensors.
   * @return Inference wall-clock latency in microseconds.
   */
  double infer(const float* obs_data, int obs_len, float* action_out) override;

 private:
  OnnxPolicyRunner() = default;  // Delegate so a failed model check still runs the destructor.
  void validate_fusion_contract();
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
 * Shared 500 Hz controller with either an asynchronous policy worker or synchronous
 * simulation. Only the control thread may step, reset, inspect history, start or stop.
 * Each episode begins with reset. Switching clocks requires stopping the worker and
 * resetting the controller, including both mailboxes.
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
    double scan_timeout_ms{80.0};
  };

  G1RealtimeController(PolicyRunner& runner, const Config& cfg);
  ~G1RealtimeController();

  void reset(const G1LowState& init_state);

  // Start / stop the asynchronous 50Hz ONNX policy inference thread
  void start_policy_thread();
  void stop_policy_thread();

  // Inject an artificial policy stall (for deterministic watchdog E-Stop verification)
  void set_simulate_stall(bool stall) noexcept { simulate_stall_.store(stall, std::memory_order_relaxed); }

  // Async mode. State timestamps must be in the same steady-clock domain as now_us().
  // When supplied, the scan timestamp uses that clock and is checked on every tick.
  G1LowCmd step_500hz(const G1LowState& state, const Command4D& cmd,
                      const std::array<float, kHeightScanDim>* height_scan = nullptr,
                      std::optional<uint64_t> scan_stamp_us = std::nullopt) noexcept;

  // Virtual clock. Both timestamps can start at zero. Runs inference synchronously at
  // tick zero and then every policy period. Wall-clock runtime has no effect on replay.
  G1LowCmd step_sim_500hz(const G1LowState& state, const Command4D& cmd,
                         const std::array<float, kHeightScanDim>* height_scan,
                         uint64_t now_us, std::optional<uint64_t> scan_stamp_us = std::nullopt) noexcept;
  // Virtual clock only. The same immutable schedule is supplied on every tick.
  // One adoption offset per policy observation, strictly inside its policy period.
  G1LowCmd step_replay_500hz(const G1LowState& state, const Command4D& cmd,
                             const std::array<float, kHeightScanDim>* height_scan,
                             uint64_t now_us, std::optional<uint64_t> scan_stamp_us,
                             std::span<const int> waits) noexcept;
  const std::array<float, kNumJoints>& last_action() const noexcept { return last_action_; }
  // Read from the control thread after each step. Valid when policy_seq != 0.
  uint64_t action_source_us() const noexcept { return action_source_us_; }

  // Caller provides runner.input_dim() floats. Repacking reads the most recent
  // sampled edge pair without advancing the temporal filter.
  void pack_observation(const G1LowState& state, const Command4D& cmd,
                        const std::array<float, kHeightScanDim>* height_scan,
                        float* out_obs) const noexcept;

  bool is_estop_active() const noexcept { return estop_active_.load(std::memory_order_relaxed); }
  uint64_t policy_ticks() const noexcept { return policy_ticks_.load(std::memory_order_relaxed); }

  static LatencyStats compute_stats(const std::vector<double>& samples_us);
  static uint64_t now_us() noexcept;

 private:
  enum class Mode { Uninitialized, Ready, Async, Simulation, Replay };
  void policy_thread_loop();
  void signal_policy() noexcept;
  PolicyActionPacket infer_policy(const PolicyObsPacket& obs, Mode mode, uint64_t sim_us) noexcept;
  G1LowCmd step_impl(const G1LowState& state, const Command4D& cmd,
                     const std::array<float, kHeightScanDim>* height_scan,
                     Mode mode, uint64_t sim_us, std::optional<uint64_t> scan_stamp_us,
                     std::span<const int> waits = {}) noexcept;
  G1LowCmd fault_command(const G1LowState& state, bool state_valid) noexcept;
  bool expired(uint64_t now, uint64_t stamp) const noexcept;
  void push_history(const G1LowState& state, const std::array<float, kNumJoints>& last_a) noexcept;

  PolicyRunner& runner_;
  const Config cfg_;
  Mode mode_{Mode::Uninitialized};
  uint64_t last_step_us_{0};
  uint64_t last_state_us_{0};
  uint64_t last_scan_us_{0};
  uint64_t action_source_us_{0};
  uint64_t action_seq_{0};
  std::array<float, kNumJoints> last_good_q_{};
  EdgeHistory edge_history_;
  EdgeHistory::Edges latest_edges_ = EdgeHistory::kUnavailable;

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
  std::atomic<uint32_t> policy_signal_{0};
  std::atomic<bool> simulate_stall_{false};
  std::atomic<bool> estop_active_{false};
  std::atomic<uint64_t> policy_ticks_{0};
  std::thread policy_thread_;
};

}  // namespace supermimic
