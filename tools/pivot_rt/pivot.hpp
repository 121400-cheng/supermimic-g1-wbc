#pragma once
// Independent SIL-only controller for deterministic paired experiments and a
// paced producer/consumer run. Physics and command transport retain 2 ms ticks.
#include <atomic>
#include <chrono>
#include <semaphore>
#include <thread>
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
#include "reflex.hpp"

namespace pivot {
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

    Reflex reflex_;
    Runner& main_;
    std::unique_ptr<Runner> backup_;
    relay::Scheduler scheduler_;
    std::vector<Durations> durations_;
    std::ofstream log_;
    std::string path_;
    bool live_{}, using_backup_{}, pending_backup_{}, fault_{}, started_{};
    uint64_t tick_{}, seq_{}, source_{}, calls_{};
    using Clock = std::chrono::steady_clock;
    Clock::time_point origin_;
    uint64_t ns() const {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-origin_).count();
    }
    struct Stamp {
        uint64_t begin{}, controller{}, fast{}, finished{}, write{};
    };
    struct Run {
        uint64_t submit{}, start{}, end{};
        bool fallback{};
    };
    std::vector<Run> runs_;
    std::vector<Stamp> stamps_;
    std::atomic<bool> done_{}, failed_{};
    std::counting_semaphore<2> wake_{0};
    std::thread worker_;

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


    relay::Action infer(const relay::Observation& packet, bool backup) {
        auto& runner = backup ? *backup_ : main_;
        relay::Action action{};
        runner.infer(packet.data(), runner.input_dim(), action.data());
        for (float a : action) if (!std::isfinite(a)) throw std::runtime_error("Non-finite policy output");
        return action;
    }
    void work() noexcept {
        try {
            for (;;) {
                wake_.acquire();
                relay::Job job;
                if (!scheduler_.try_take(job)) {
                    if (done_.load()) return;
                    throw std::logic_error("No job after wakeup");
                }
                auto& r = runs_.at(job.token.seq);
                r.start = ns();
                auto action = infer(job.obs, job.token.fallback);
                r.end = ns();
                // The worker really runs concurrently. Charge measured queue and
                // inference time, and never make a job visible before it returns.
                if (!scheduler_.finish(job.token, job.token.submitted_ns + r.end - r.submit, action))
                    throw std::logic_error("Wrong job token");
            }
        } catch (...) { failed_.store(true); }
    }
    void shutdown() {
        if (!worker_.joinable()) return;
        done_.store(true);
        wake_.release();
        worker_.join();
    }
    relay::Decision update(uint64_t now, uint64_t sensor) {
        relay::Decision d;
        if (!backup_) {
            if (sampler_.sampled) {
                ++calls_;
                sampler_.active = infer(sampler_.packet, false);
                source_ = sensor;
                ++seq_;
                d.posted = true;
                d.mode = relay::Mode::adopted;
            } else d.mode = relay::Mode::held;
            d.seq = seq_;
            return d;
        }
        d = scheduler_.poll(now*1000, sensor*1000, sampler_.sampled ? &sampler_.packet : nullptr);
        if (d.mode == relay::Mode::stopped || failed_.load()) { fault_ = true; return d; }
        if (d.mode == relay::Mode::adopted) {
            using_backup_ = pending_backup_;
            sampler_.active = d.action;
            source_ = now - d.age_ns/1000;
        }
        if (d.posted) {
            ++calls_;
            pending_backup_ = d.fallback;
            if (live_) {
                auto& r = runs_.at(tick_/10+1);
                r.fallback = d.fallback;
                r.submit = ns();
                wake_.release();
            } else {
                relay::Job job;
                if (!scheduler_.try_take(job)) throw std::logic_error("Lost worker request");
                const auto service = durations_.at(job.token.seq-1)[d.fallback];
                const auto action = infer(job.obs,d.fallback);
                if (!scheduler_.finish(job.token,job.token.submitted_ns+service,action))
                    throw std::logic_error("Lost worker completion");
            }
        }
        return d;
    }
public:
    Controller(Runner& runner, const Core::Config& cfg, std::string mode,
               std::string timing, std::string fallback, std::string path)
        : core_(sampler_, cfg), cfg_(cfg), reflex_(mode), main_(runner),
          path_(path), live_(timing=="live") {
        if (cfg.policy_period_ms!=20 || cfg.watchdog_timeout_ms!=60 ||
            main_.input_dim()!=sampler_.input_dim()) throw std::invalid_argument("Unexpected Pivot contract");
        if (!timing.empty()) {
            if (live_) { stamps_.resize(300000); runs_.resize(30001); }
            else durations_ = read_times(timing);
            backup_ = std::make_unique<Runner>(fallback,1);
            if (backup_->input_dim()!=sampler_.input_dim()) throw std::invalid_argument("Wrong backup contract");
        }
        if (path.empty() || std::filesystem::exists(path) ||
            (live_ && (std::filesystem::exists(path+".wall") || std::filesystem::exists(path+".jobs"))))
            throw std::invalid_argument("Expected fresh diagnostics file");
        log_.exceptions(std::ios::failbit|std::ios::badbit);
        log_.open(path);
        log_ << std::setprecision(10)
             << "tick,sensor_us,posted,adopted,seq,timeout,fallback,holding_backup,score_l,score_r,"
                "hit,cut,bias,phase,strength,lateral,prediction\n";
    }
    ~Controller() { shutdown(); }
    void reset(const State& state) {
        if (started_) throw std::logic_error("One experiment per output");
        core_.reset(state);
        reflex_.reset();
        scheduler_.reset_quiescent();
        if (live_) worker_ = std::thread([this]{ work(); });
        started_=true;
    }
    void begin_tick(int k) {
        if (!live_) return;
        if (k==0) origin_=Clock::now();
        else std::this_thread::sleep_until(origin_+std::chrono::microseconds(2000LL*k));
        stamps_.at(k).begin = ns();
    }
    void after_write() {
        if (live_) stamps_.at(tick_-1).write = ns();
    }
    void stop_policy_thread() {
        shutdown();
        log_.close();
        if (!live_) return;
        if (failed_.load()) throw std::runtime_error("Inference thread failed");
        std::ofstream wall, jobs;
        wall.exceptions(std::ios::failbit|std::ios::badbit);
        jobs.exceptions(std::ios::failbit|std::ios::badbit);
        wall.open(path_+".wall"); jobs.open(path_+".jobs");
        wall << "tick,begin,controller,fast,finished,write\n";
        jobs << "slot,submit,start,end,fallback\n";
        for (size_t k=0;k<tick_;++k) {
            const auto& t=stamps_[k];
            wall << k << ',' << t.begin << ',' << t.controller << ',' << t.fast << ','
                 << t.finished << ',' << t.write << '\n';
        }
        for (size_t k=1;k<runs_.size();++k) {
            const auto& t=runs_[k];
            if (t.submit) jobs << k << ',' << t.submit << ',' << t.start << ',' << t.end << ',' << t.fallback << '\n';
        }
        wall.close(); jobs.close();
    }
    uint64_t policy_ticks() const noexcept { return calls_; }
    const relay::Action& last_action() const noexcept { return sampler_.active; }
    uint64_t action_source_us() const noexcept { return source_; }
    Cmd step_sim_500hz(const State& s, const supermimic::Command4D& cmd, const Grid* grid,
                       uint64_t now, std::optional<uint64_t> scan_stamp) {
        if (!started_ || now != tick_*2000) throw std::logic_error("Clock discontinuity");
        if (live_) stamps_[tick_].controller = ns();
        sampler_.sampled = false;
        auto out = core_.step_sim_500hz(s,cmd,grid,now,scan_stamp);
        fault_ |= out.estop_active;
        relay::Decision d;
        Effect e;
        if (!fault_) d = update(now,s.timestamp_us);
        if (live_) stamps_[tick_].fast = ns();
        if (!fault_) {
            out.policy_seq = d.seq;
            for (int j=0;j<29;++j) {
                out.q_des[j] = cfg_.default_q[j] + cfg_.action_scale[j]*sampler_.active[j];
                float tau = cfg_.kp[j]*(out.q_des[j]-s.q[j])-cfg_.kd[j]*s.dq[j];
                if (!std::isfinite(tau)) throw std::runtime_error("Nonfinite PD request");
                out.tau_total[j]=std::clamp(tau,-cfg_.torque_limit[j],cfg_.torque_limit[j]);
            }
            e = reflex_.step(s,out,cfg_,sampler_.packet,tick_,!using_backup_ && !d.timeout);
        } else if (!out.estop_active) {
            out = {};
            out.estop_active = true;
            out.q_des = s.q;
            out.kd.fill(cfg_.kd_estop);
            for (int j=0;j<29;++j)
                out.tau_total[j]=std::clamp(-cfg_.kd_estop*s.dq[j],-cfg_.torque_limit[j],cfg_.torque_limit[j]);
        }
        if (live_) stamps_[tick_].finished = ns();
        log_ << tick_ << ',' << s.timestamp_us << ',' << d.posted << ',' << (d.mode==relay::Mode::adopted)
             << ',' << out.policy_seq << ',' << d.timeout << ',' << d.fallback << ',' << using_backup_
             << ',' << e.score[0] << ',' << e.score[1] << ',' << e.hit << ',' << e.gain_cut << ',' << e.bias
             << ',' << e.phase << ',' << e.strength << ',' << e.lateral << ',' << e.prediction << '\n';
        ++tick_;
        return out;
    }
};
} // namespace pivot
