#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "g1_realtime_controller.hpp"

namespace supermimic {

// Offline, single-threaded command link. Call once per 500 Hz tick, including
// during simulated outages. No device feedback or wall clock is consulted.
class CommandTransport {
 public:
  struct Config {
    int delay_ticks{0}, jitter_ticks{0};
    int drop_start{-1}, drop_ticks{0}, freeze_tick{-1};
    uint32_t seed{11};
    uint64_t source_timeout_us{120000}, send_timeout_us{60000};
    float kd_estop{4.0f};
  };

  struct Packet {
    G1LowCmd cmd{};
    uint64_t source_us{0};  // Original policy input sample, unchanged across PD updates.
    uint64_t sent_us{0};    // Transmission time of this particular PD update.
    uint64_t seq{0};        // Link sequence, independent of the slower policy sequence.
  };

  CommandTransport(const Config& cfg, const G1LowCmd& idle)
      : cfg_(cfg), rng_(cfg.seed), applied_{idle} {
    if (cfg.delay_ticks < 0 || cfg.jitter_ticks < 0 ||
        cfg.delay_ticks > 300000 || cfg.jitter_ticks > 300000 ||
        cfg.drop_start < -1 || cfg.drop_ticks < 0 || cfg.freeze_tick < -1 ||
        !cfg.send_timeout_us || !cfg.source_timeout_us ||
        !std::isfinite(cfg.kd_estop) || cfg.kd_estop < 0 ||
        idle.estop_active || idle.policy_seq || !valid(idle)) {
      throw std::invalid_argument("Invalid simulated command link or idle command");
    }
    // Each bucket represents one arrival tick. Simultaneous arrivals coalesce
    // to the newest transmission, so the hot path never allocates or sorts.
    arrivals_.resize(1 + cfg.delay_ticks + cfg.jitter_ticks);
  }

  const Packet& push(const G1LowCmd& out, uint64_t source_us, uint64_t now_us) noexcept {
    if (applied_.cmd.estop_active) return applied_;
    const uint64_t k = tick_++;
    if (!k) applied_.sent_us = now_us;  // Startup grace starts on the first tick.
    if (out.estop_active) {
      // Local software override bypasses all queued traffic and remains latched.
      if (valid(out)) applied_ = {out, now_us, now_us, k + 1};
      return stop("local_stop");
    }
    if (now_us < last_us_) return stop("invalid");
    last_us_ = now_us;

    const auto delay = next_delay();
    const bool frozen = cfg_.freeze_tick >= 0 && k >= static_cast<uint64_t>(cfg_.freeze_tick);
    const bool lost = cfg_.drop_start >= 0 && k >= static_cast<uint64_t>(cfg_.drop_start) &&
                      k - cfg_.drop_start < static_cast<uint64_t>(cfg_.drop_ticks);
    if (frozen || lost) {
      ++dropped_;
    } else {
      auto& slot = arrivals_[(k + delay) % arrivals_.size()];
      if (slot.seq) ++rejected_;
      slot = {out, source_us, now_us, k + 1};
    }

    auto& due = arrivals_[k % arrivals_.size()];
    const Packet* candidate = &applied_;
    if (due.seq) {
      if (due.seq <= applied_.seq || due.cmd.policy_seq < applied_.cmd.policy_seq ||
          (applied_.cmd.policy_seq && due.source_us < applied_.source_us)) {
        ++rejected_;  // A late arrival cannot roll back a newer target.
      } else if (!valid(due.cmd) || (due.cmd.policy_seq && due.source_us > due.sent_us)) {
        return stop("invalid");
      } else if (due.cmd.policy_seq && due.cmd.policy_seq == applied_.cmd.policy_seq &&
                 due.source_us != applied_.source_us) {
        ++rejected_;  // Re-stamping the same policy action cannot renew it.
      } else {
        candidate = &due;
      }
    }
    // Recheck held packets every tick. A new transmission can still carry an
    // expired policy action, and a frozen sender must never refresh its age.
    if (now_us - candidate->sent_us > cfg_.send_timeout_us) return stop("send_timeout");
    if (candidate->cmd.policy_seq && now_us - candidate->source_us > cfg_.source_timeout_us)
      return stop("source_timeout");
    if (candidate == &due) applied_ = due;
    due.seq = 0;
    return applied_;
  }

  const char* reason() const noexcept { return reason_; }
  uint64_t dropped() const noexcept { return dropped_; }
  uint64_t rejected() const noexcept { return rejected_; }

 private:
  uint64_t next_delay() noexcept {
    if (!cfg_.jitter_ticks) return cfg_.delay_ticks;
    const int lo = std::max(0, cfg_.delay_ticks - cfg_.jitter_ticks);
    const int span = cfg_.delay_ticks + cfg_.jitter_ticks - lo + 1;
    // Standardized MT19937 outputs; independent of uniform_int_distribution implementations.
    return lo + ((static_cast<uint64_t>(rng_()) * span) >> 32);
  }

  static bool valid(const G1LowCmd& cmd) noexcept {
    for (const auto* field : {&cmd.q_des, &cmd.dq_des, &cmd.kp, &cmd.kd, &cmd.tau_ff, &cmd.tau_total})
      for (float x : *field) if (!std::isfinite(x)) return false;
    return true;
  }

  const Packet& stop(const char* reason) noexcept {
    reason_ = reason;
    auto& cmd = applied_.cmd;
    cmd.estop_active = true;
    cmd.kp.fill(0);
    cmd.kd.fill(cfg_.kd_estop);
    cmd.dq_des.fill(0);
    cmd.tau_ff.fill(0);
    cmd.tau_total.fill(0);  // Diagnostic only. This link has no motor feedback.
    return applied_;
  }

  Config cfg_;
  std::mt19937 rng_;
  Packet applied_;
  std::vector<Packet> arrivals_;
  uint64_t tick_{0}, last_us_{0}, dropped_{0}, rejected_{0};
  const char* reason_{"none"};
};

}  // namespace supermimic
