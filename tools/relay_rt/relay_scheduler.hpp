#pragma once

// Standalone C++17 SPSC adapter. One controller calls poll() with a monotonic
// nanosecond clock. One worker calls try_take() and finish() on that same clock.
// Wake the worker externally when posted is true. No inference, waiting, memory
// allocation, pacing or motor I/O occurs here. Waiting/Stopped carry NO action.
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace relay {
using Time = std::uint64_t;
constexpr Time ms = 1'000'000, period = 20 * ms, poll_step = 2 * ms;
constexpr unsigned recovery = 50;
using Observation = std::array<float, 999>;
using Action = std::array<float, 29>;

enum class Policy { primary, fallback, adaptive };
enum class Mode { waiting, adopted, held, stopped };
enum class Fault { none, age, clock, input, output };

struct Token {
    Time epoch{}, seq{}, sample_ns{}, submitted_ns{};
    bool fallback{};
};
struct Job {
    Token token{};
    Observation obs{};
};
struct Decision {
    Mode mode{Mode::waiting};
    Fault fault{Fault::none};
    bool posted{}, fallback{}, busy{}, timeout{}, discarded{}, deferred{};
    Time seq{}, age_ns{};
    Action action{};
    bool valid() const noexcept { return mode == Mode::adopted || mode == Mode::held; }
};

class Scheduler {
    // Controller owns Empty and Ready. Worker owns Queued and Running. The
    // request cannot be overwritten or cancelled while the worker owns it.
    enum class State : unsigned { empty, queued, running, ready };
    static_assert(std::atomic<State>::is_always_lock_free, "Need lock-free mailbox state");
    std::atomic<State> state_{State::empty};
    Job job_{}, pending_{};
    Action result_{}, held_{};
    Time finished_{}, epoch_{1}, start_{}, last_{}, slot_{}, seq_{}, sample_{};
    bool started_{}, expired_{}, staged_{};
    unsigned remaining_{};
    Fault fault_{Fault::none};
    const Policy policy_;
    const Time limit_;
    const bool retry_;

    template<class Values>
    static bool finite(const Values& x) noexcept {
        for (float v : x) if (!std::isfinite(v)) return false;
        return true;
    }
    Decision stop(Decision d, Fault reason) noexcept {
        fault_ = reason;
        d.mode = Mode::stopped;
        d.fault = reason;
        d.seq = d.age_ns = 0;
        d.action = {};
        return d;
    }

public:
    explicit Scheduler(Policy policy = Policy::adaptive, Time max_age_ns = 60 * ms,
                       bool retry_latest = true) noexcept
        : policy_(policy), limit_(max_age_ns), retry_(retry_latest) {}

    // Only after the previous worker has quiesced. An old epoch can never
    // publish into the next run, even when the release sequence starts over.
    void reset_quiescent() noexcept {
        ++epoch_;
        started_ = expired_ = staged_ = false;
        slot_ = seq_ = remaining_ = 0;
        fault_ = Fault::none;
        state_.store(State::empty, std::memory_order_relaxed);
    }

    bool try_take(Job& out) noexcept {
        if (state_.load(std::memory_order_acquire) != State::queued) return false;
        out = job_;
        state_.store(State::running, std::memory_order_release);
        return true;
    }

    bool finish(const Token& token, Time finished_ns, const Action& result) noexcept {
        if (state_.load(std::memory_order_acquire) != State::running) return false;
        const auto& t = job_.token;
        if (token.epoch != t.epoch || token.seq != t.seq || token.fallback != t.fallback ||
            token.sample_ns != t.sample_ns || token.submitted_ns != t.submitted_ns) return false;
        result_ = result;
        finished_ = finished_ns;
        state_.store(State::ready, std::memory_order_release);
        return true;
    }

    // Pass the current observation at the first poll in each 20 ms slot,
    // nullptr at other polls. If the worker is busy, retain just this slot's
    // observation on the controller side. It may launch at a later poll ONLY
    // inside its original window. Never renew its sample time or replay a FIFO.
    Decision poll(Time now, Time sample_ns, const Observation* obs) noexcept {
        Decision d;
        if (fault_ != Fault::none) return stop(d, fault_);
        if (started_ && now <= last_) return stop(d, Fault::clock);
        if (!started_) {
            started_ = true;
            start_ = now;
        }
        last_ = now;
        if (now - (seq_ ? sample_ : start_) > limit_) return stop(d, Fault::age);

        auto state = state_.load(std::memory_order_acquire);
        if (state != State::empty) {
            const auto& t = job_.token;
            const auto age = now - t.sample_ns;
            // A worker may finish between the caller reading its clock and
            // this acquire. Defer that result until its timestamp is visible.
            const bool available = state == State::ready && finished_ <= now;
            if (!expired_ && (age > period || (age == period && !available))) {
                d.timeout = expired_ = true;
                if (policy_ == Policy::adaptive) remaining_ = recovery;
            }
            if (available) {
                if (finished_ < t.submitted_ns) return stop(d, Fault::clock);
                if (!finite(result_)) return stop(d, Fault::output);
                if (expired_) {
                    d.discarded = true;
                } else {
                    seq_ = t.seq;
                    sample_ = t.sample_ns;
                    held_ = result_;
                    d.mode = Mode::adopted;
                    if (remaining_) --remaining_;
                }
                state = State::empty;
                state_.store(state, std::memory_order_release);
            }
        }
        if (now - (seq_ ? sample_ : start_) >= limit_) return stop(d, Fault::age);
        if (seq_) {
            if (d.mode != Mode::adopted) d.mode = Mode::held;
            d.seq = seq_;
            d.age_ns = now - sample_;
            d.action = held_;
        }
        const Time slot = (now-start_) / period + 1;
        if (slot > slot_) {
            slot_ = slot;
            staged_ = false;
            if (obs) {
                if (sample_ns > now || now-sample_ns >= period ||
                    (pending_.token.epoch == epoch_ && sample_ns <= pending_.token.sample_ns) || !finite(*obs))
                    return stop(d, Fault::input);
                d.busy = state != State::empty;
                pending_.token = {epoch_, slot, sample_ns, now, false};
                staged_ = !d.busy || retry_;
                if (staged_) pending_.obs = *obs;
            }
        }
        if (staged_ && now-pending_.token.sample_ns >= period) staged_ = false;
        if (staged_ && state == State::empty) {
            d.fallback = policy_ == Policy::fallback || remaining_ != 0;
            d.deferred = pending_.token.submitted_ns != now;
            expired_ = staged_ = false;
            job_ = pending_;
            job_.token.submitted_ns = now;
            job_.token.fallback = d.fallback;
            state_.store(State::queued, std::memory_order_release);
            d.posted = true;
        }
        return d;
    }
};
}  // namespace relay
