#pragma once

// Deterministic SIL only. ONNX runs on the calling thread. The scheduler makes
// its result visible at the recorded completion time, while the plant continues
// to integrate the previously adopted command at every intervening 2 ms tick.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "g1_realtime_controller.hpp"
#include "../relay_rt/relay_scheduler.hpp"
#include "recovery.hpp"

namespace rebound {

class Controller {
    using Core = supermimic::G1RealtimeController;
    using Runner = supermimic::OnnxPolicyRunner;
    using State = supermimic::G1LowState;
    using Cmd = supermimic::G1LowCmd;
    using Grid = std::array<float, supermimic::kHeightScanDim>;
    using Durations = std::array<relay::Time, 2>;

    // The original controller owns sensor validation, history, edge filtering
    // and 50 Hz sampling. Its capture-only runner never commands the plant.
    // Replace only the history of actions with those in effect *before* each
    // sampling boundary. An adoption on the boundary is visible next sample.
    struct Sampler final : supermimic::PolicyRunner {
        relay::Observation packet{};
        relay::Action active{};
        bool sampled{};
        int input_dim() const noexcept override { return supermimic::kFusionInputDim; }
        double infer(const float* x, int n, float* placeholder) override {
            constexpr int end = supermimic::kHistFlatDim, joints = supermimic::kNumJoints;
            constexpr int first = end - joints * supermimic::kHistoryLen;
            if (n != input_dim()) throw std::logic_error("Bad observation size");
            std::copy_n(x, first, packet.begin());
            std::memmove(packet.data()+first, packet.data()+first+joints, (end-first-joints)*sizeof(float));
            std::copy(active.begin(), active.end(), packet.begin()+end-joints);
            std::copy(x+end, x+n, packet.begin()+end);
            std::fill_n(placeholder, joints, 0.f);
            sampled = true;
            return 0.;
        }
    } sampler_;
    Core core_;
    const Core::Config cfg_;
    Recovery recovery_;
    Runner& main_;
    std::unique_ptr<Runner> fallback_;
    std::vector<Durations> durations_;
    relay::Scheduler scheduler_;
    std::ofstream log_;
    uint64_t tick_{}, slot_{}, calls_{}, source_us_{};
    bool reset_{}, next_fallback_{}, using_fallback_{};
    int fault_{};

    struct Report {
        relay::Decision d{};
        Intervention effect{};
        uint64_t slot{}, source{}, service{};
    };

    static std::vector<Durations> read_times(const std::string& file) {
        std::ifstream input(file);
        std::vector<Durations> times;
        for (std::string line; std::getline(input, line);) {
            std::istringstream row(line);
            std::string token;
            Durations ns{};
            for (auto& value : ns) {
                if (!(row >> token)) throw std::invalid_argument("Missing latency");
                const auto end = token.data()+token.size();
                const auto [tail, error] = std::from_chars(token.data(), end, value);
                if (error != std::errc{} || tail != end || value > 600'000*relay::ms)
                    throw std::invalid_argument("Invalid latency in ns");
            }
            if ((row >> token) || times.size() >= 30000) throw std::invalid_argument("Invalid latency table");
            times.push_back(ns);
        }
        if (!input.eof() || times.empty()) throw std::invalid_argument("Missing or unreadable latency file");
        return times;
    }

    relay::Action run(const relay::Observation& packet, Report& report) {
        relay::Action action{};
        auto& runner = report.d.fallback ? *fallback_ : main_;
        ++calls_;
        const auto finite = [&] {
            return std::all_of(action.begin(), action.end(), [](float v) { return std::isfinite(v); });
        };
        try {
            runner.infer(packet.data(), runner.input_dim(), action.data());
            if (finite()) {
                if (report.d.fallback) recovery_.reset();
                else report.effect = recovery_.apply(packet, action);
                if (finite()) return action;
            }
        } catch (...) {
            // As in G1RealtimeController, inference failures latch damping.
        }
        fault_ = static_cast<int>(relay::Fault::output);
        return {};
    }

    void step_policy(uint64_t now, uint64_t stamp, Report& r) {
        auto& d = r.d;
        if (!fallback_) {
            d.mode = sampler_.sampled ? relay::Mode::adopted : relay::Mode::held;
            if (sampler_.sampled) {
                d.posted = true;
                r.slot = ++slot_;
                r.source = source_us_ = stamp;
                const auto action = run(sampler_.packet, r);
                if (!fault_) sampler_.active = action;
            }
            d.seq = slot_;
            d.age_ns = 1000*(now-source_us_);
            return;
        }
        // Charge both sensor age and observed service time to the 20 ms budget.
        if (tick_/10 >= durations_.size()) throw std::out_of_range("Incomplete latency schedule");
        d = scheduler_.poll(now*1000, stamp*1000, sampler_.sampled ? &sampler_.packet : nullptr);
        if (d.mode == relay::Mode::stopped) {
            fault_ = static_cast<int>(d.fault);
            return;
        }
        if (d.mode == relay::Mode::adopted) {
            sampler_.active = d.action;
            source_us_ = now - d.age_ns/1000;
            using_fallback_ = next_fallback_;
        }
        if (d.timeout) recovery_.reset();
        if (!d.posted) return;
        relay::Job job;
        if (!scheduler_.try_take(job)) throw std::logic_error("Missing scheduled inference");
        r.slot = job.token.seq;
        r.source = job.token.sample_ns/1000;
        r.service = durations_.at(r.slot-1)[d.fallback];
        next_fallback_ = d.fallback;
        const auto action = run(job.obs, r);
        if (!fault_ && !scheduler_.finish(job.token, job.token.submitted_ns + r.service, action))
            throw std::logic_error("Unmatched completion");
    }

    void record(uint64_t now, uint64_t stamp, const Report& r) {
        if (!log_.is_open()) return;
        const auto& d = r.d;
        const auto& i = r.effect;
        log_ << tick_ << ',' << now << ',' << stamp << ',' << d.posted << ',' << r.slot << ','
             << r.source << ',' << r.service << ',' << d.fallback << ',' << d.busy << ',' << d.deferred << ','
             << (!fault_ && d.mode == relay::Mode::adopted) << ',' << (!fault_ && d.mode == relay::Mode::held) << ','
             << (!fault_ && d.mode == relay::Mode::waiting) << ',' << d.timeout << ',' << d.discarded << ','
             << (fault_ != 0) << ',' << fault_ << ',' << (fault_ ? 0 : d.seq) << ','
             << (fault_ ? 0 : d.age_ns/1000) << ',' << (!fault_ && using_fallback_);
        for (const auto& pair : {i.wall, i.support, i.release, i.pit})
            log_ << ',' << pair[0] << ',' << pair[1];
        log_ << ',' << i.unload << ',' << i.balance << ',' << i.peak << ',' << i.margin << '\n';
    }

public:
    Controller(Runner& runner, const Core::Config& cfg, std::string mode,
               std::string timing_file, std::string fallback_path, std::string diagnostics_file)
        : core_(sampler_, cfg), cfg_(cfg), recovery_(mode, cfg_), main_(runner) {
        if (cfg_.policy_period_ms != 20 || cfg_.watchdog_timeout_ms != 60 ||
            main_.input_dim() != sampler_.input_dim())
            throw std::invalid_argument("Rebound requires 50 Hz, 60 ms watchdog and 999 inputs");
        if (!timing_file.empty()) {
            durations_ = read_times(timing_file);
            if (fallback_path.empty()) throw std::invalid_argument("Missing fallback model");
            fallback_ = std::make_unique<Runner>(fallback_path, 1);
            if (fallback_->input_dim() != sampler_.input_dim()) throw std::invalid_argument("Invalid fallback");
        }
        if (!diagnostics_file.empty()) {
            if (std::filesystem::exists(diagnostics_file)) throw std::invalid_argument("Diagnostic file exists");
            log_.exceptions(std::ios::badbit | std::ios::failbit);
            log_.open(diagnostics_file);
            log_ << std::setprecision(10)
                 << "tick,now_us,sensor_us,posted,slot,source_us,service_ns,fallback,busy,deferred,"
                    "adopted,held,waiting,timeout,discarded,stop,fault,seq,age_us,using_fallback,"
                    "wall_l,wall_r,support_l,support_r,release_l,release_r,pit_l,pit_r,unload,balance,peak,margin\n";
        }
    }

    void reset(const State& state) {
        core_.reset(state);
        sampler_.packet = {};
        sampler_.active = {};
        scheduler_.reset_quiescent();
        recovery_.reset();
        tick_ = slot_ = calls_ = source_us_ = 0;
        using_fallback_ = next_fallback_ = false;
        fault_ = 0;
        reset_ = true;
    }
    void stop_policy_thread() { if (log_.is_open()) log_.close(); }
    uint64_t policy_ticks() const noexcept { return calls_; }
    const relay::Action& last_action() const noexcept { return sampler_.active; }
    uint64_t action_source_us() const noexcept { return source_us_; }

    Cmd step_sim_500hz(const State& state, const supermimic::Command4D& cmd,
                       const Grid* scan, uint64_t now, std::optional<uint64_t> scan_stamp) {
        if (!reset_) throw std::logic_error("Reset before simulation");
        sampler_.sampled = false;
        Cmd out = core_.step_sim_500hz(state, cmd, scan, now, scan_stamp);
        Report report;
        if (!fault_ && out.estop_active) fault_ = 5;
        if (!fault_ && now != tick_*2000) fault_ = static_cast<int>(relay::Fault::clock);
        if (!fault_) {
            step_policy(now, state.timestamp_us, report);
            out.policy_seq = report.d.seq;
            // Use the original PD gains and telemetry contract. During startup
            // the neutral target is held with seq=0 until first adoption.
            for (int j = 0; j < supermimic::kNumJoints; ++j) {
                out.q_des[j] = cfg_.default_q[j] + cfg_.action_scale[j] * sampler_.active[j];
                const float tau = cfg_.kp[j]*(out.q_des[j]-state.q[j]) - cfg_.kd[j]*state.dq[j];
                if (!std::isfinite(out.q_des[j]) || !std::isfinite(tau)) fault_ = 4;
                out.tau_total[j] = std::clamp(tau, -cfg_.torque_limit[j], cfg_.torque_limit[j]);
            }
        }
        if (fault_ && !out.estop_active) {
            out = {};
            out.estop_active = true;
            out.q_des = state.q;
            out.kd.fill(cfg_.kd_estop);
            for (int j = 0; j < supermimic::kNumJoints; ++j)
                out.tau_total[j] = std::clamp(-cfg_.kd_estop*state.dq[j], -cfg_.torque_limit[j], cfg_.torque_limit[j]);
        }
        if (fault_) out.policy_seq = 0;
        record(now, state.timestamp_us, report);
        ++tick_;
        return out;
    }
};
}  // namespace rebound
