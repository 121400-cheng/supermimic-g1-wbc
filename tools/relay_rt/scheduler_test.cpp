// C++17 offline harness. The mutex, condition variable and streams belong
// exclusively to the tests. The scheduling header has no waiting primitives.
#include "relay_scheduler.hpp"
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace relay;

static void ensure(bool ok) {
    if (!ok) {
        std::cerr << "Relay scheduler invariant failed\n";
        std::abort();
    }
}

static void boundaries() {
    Scheduler s;
    Observation x{};
    Action a{};
    Job job;
    ensure(s.poll(0, 0, &x).posted && s.try_take(job));
    const auto first_job = job.token;
    ensure(s.finish(job.token, period, a) && !s.finish(job.token, period, a));
    auto d = s.poll(period, period, &x);
    ensure(d.mode == Mode::adopted && d.posted && d.seq == 1 && d.age_ns == period);
    ensure(s.try_take(job) && !s.finish(first_job, period, a));
    ensure(s.finish(job.token, 2*period, a));
    // Timely computation, late adoption. This must not refresh the old action.
    d = s.poll(2*period+1, 2*period+1, &x);
    ensure(d.discarded && d.timeout && d.fallback && d.seq == 1 && d.mode == Mode::held);
    ensure(s.try_take(job));
    d = s.poll(60*ms, 60*ms, &x);
    ensure(d.fault == Fault::age && !d.valid() && !d.posted);
    ensure(s.finish(job.token, 61*ms, a));
    ensure(s.poll(62*ms, 62*ms, &x).mode == Mode::stopped);

    s.reset_quiescent();
    ensure(s.poll(0, 0, &x).posted && s.try_take(job));
    ensure(!s.finish(first_job, ms, a) && !s.try_take(job));
    ensure(s.poll(period, period, &x).busy);
    ensure(s.poll(2*period, 2*period, &x).busy);
    ensure(s.poll(3*period, 3*period, &x).mode == Mode::stopped);
    s.reset_quiescent();
    ensure(s.poll(3*ms, 4*ms, &x).fault == Fault::input);
    s.reset_quiescent();
    ensure(s.poll(25*ms, 5*ms, &x).fault == Fault::input);
    s.reset_quiescent();
    ensure(s.poll(5*ms, 0, &x).posted && s.try_take(job));
    ensure(s.finish(job.token, 4*ms, a));
    ensure(s.poll(6*ms, 0, nullptr).fault == Fault::clock);
    s.reset_quiescent();
    ensure(s.poll(0, 0, &x).posted && s.try_take(job));
    a[10] = std::numeric_limits<float>::quiet_NaN();
    ensure(s.finish(job.token, ms, a));
    ensure(s.poll(2*ms, 0, nullptr).fault == Fault::output);
    s.reset_quiescent();
    x[998] = std::numeric_limits<float>::infinity();
    ensure(s.poll(0, 0, &x).fault == Fault::input);
    s.reset_quiescent();
    s.poll(8*ms, 0, nullptr);
    ensure(s.poll(7*ms, 0, nullptr).fault == Fault::clock);

    // Defer one fresh sample, never its timestamp. The caller can recycle
    // its input buffer as soon as poll() returns.
    s.reset_quiescent();
    x = {};
    a = {};
    ensure(s.poll(0, 0, &x).posted && s.try_take(job));
    x[11] = 1;
    ensure(s.poll(period, period, &x).busy);
    x[11] = 2;
    ensure(s.finish(job.token, 22*ms, a));
    d = s.poll(22*ms, 0, nullptr);
    ensure(d.deferred && d.discarded && d.posted && d.fallback && s.try_take(job));
    ensure(job.obs[11] == 1 && job.token.sample_ns == period && job.token.submitted_ns == 22*ms);
    ensure(s.finish(job.token, 40*ms, a));
    d = s.poll(40*ms, 40*ms, &x);
    ensure(d.mode == Mode::adopted && d.age_ns == period && d.seq == 2);
}

static void threaded(unsigned count) {
    Scheduler scheduler;
    std::mutex mu;
    std::condition_variable cv;
    unsigned sent = 0, done = 0;
    std::thread worker([&] {
        Job job;
        Action result{};
        for (unsigned i = 1; i <= count; ++i) {
            {
                std::unique_lock<std::mutex> guard(mu);
                cv.wait(guard, [&] { return sent == i; });
            }
            ensure(scheduler.try_take(job) && job.token.seq == i);
            for (unsigned j = 0; j < job.obs.size(); ++j)
                ensure(job.obs[j] == static_cast<float>(i+j));
            for (unsigned j = 0; j < result.size(); ++j) result[j] = static_cast<float>(i+3*j);
            ensure(scheduler.finish(job.token, job.token.submitted_ns+ms, result));
            {
                std::lock_guard<std::mutex> guard(mu);
                done = i;
            }
            cv.notify_one();
        }
    });
    Observation x{};
    for (unsigned i = 1; i <= count; ++i) {
        const auto now = (i-1)*period;
        for (unsigned j = 0; j < x.size(); ++j) x[j] = static_cast<float>(i+j);
        ensure(scheduler.poll(now, now, &x).posted);
        {
            std::lock_guard<std::mutex> guard(mu);
            sent = i;
        }
        cv.notify_one();
        // Race a poll against the worker. A future-dated result is not ready.
        ensure(scheduler.poll(now+ms/2, now, nullptr).mode != Mode::adopted);
        {
            std::unique_lock<std::mutex> guard(mu);
            cv.wait(guard, [&] { return done == i; });
        }
        const auto d = scheduler.poll(now+poll_step, now, nullptr);
        ensure(d.mode == Mode::adopted && d.seq == i && d.age_ns == poll_step);
        for (unsigned j = 0; j < d.action.size(); ++j)
            ensure(d.action[j] == static_cast<float>(i+3*j));
    }
    worker.join();
}

// Encode every poll, including initial dispatch and the final deadline. The
// Python reference compares the full binary stream, not just aggregate rates.
static void emit(const Decision& d) {
    ensure((d.fault == Fault::none || d.fault == Fault::age) &&
           d.age_ns % poll_step == 0 && d.age_ns/poll_step < 256 && d.seq < (Time{1} << 48));
    const Time code = static_cast<Time>(d.mode) | (d.posted << 2) | (d.fallback << 3) |
                      (d.busy << 4) | (d.timeout << 5) | (d.discarded << 6) | (d.deferred << 7) |
                      ((d.age_ns/poll_step) << 8) | (d.seq << 16);
    unsigned char bytes[8];
    for (unsigned k = 0; k < 8; ++k) bytes[k] = static_cast<unsigned char>(code >> (8*k));
    std::cout.write(reinterpret_cast<const char*>(bytes), 8);
}

struct Durations { Time primary, fallback; };

static void replay(const std::vector<Durations>& slots, Policy policy, Time limit, bool retry) {
    Scheduler s(policy, limit, retry);
    Job job;
    Observation x{};
    Action a{};
    Time end = slots.size()*period, finish = 0;
    bool running = false;
    for (Time now = 0; now <= end; now += poll_step) {
        if (running && finish <= now) {
            ensure(s.finish(job.token, finish, a));
            running = false;
        }
        const auto d = s.poll(now, now, now < end && now % period == 0 ? &x : nullptr);
        if (d.posted) {
            ensure(!running && s.try_take(job) && job.token.sample_ns == now-now%period &&
                   job.token.submitted_ns == now && d.deferred == (now % period != 0) &&
                   job.token.seq == now/period+1 && job.token.fallback == d.fallback);
            const auto& interval = slots.at(now/period);
            const auto duration = d.fallback ? interval.fallback : interval.primary;
            ensure(duration <= std::numeric_limits<Time>::max()-now);
            finish = now+duration;
            running = true;
        }
        if (d.valid()) ensure(d.age_ns == now-(d.seq-1)*period && d.age_ns < limit);
        if (d.mode == Mode::adopted) ensure(d.age_ns <= period);
        emit(d);
    }
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    if (argc == 1) {
        boundaries();
        constexpr unsigned count = 50000;
        threaded(count);
        std::cout << "{\"boundary_pass\":true,\"threaded_transfers\":" << count
                  << ",\"scheduler_bytes\":" << sizeof(Scheduler) << "}\n";
        return 0;
    }
    ensure(argc == 3);
    const std::string mode = argv[1];
    ensure(mode == "primary" || mode == "fallback" || mode == "adaptive" || mode == "skip_busy");
    const Policy policy = mode == "primary" ? Policy::primary :
                          mode == "fallback" ? Policy::fallback : Policy::adaptive;
    const Time limit = std::stoull(argv[2])*ms;
    ensure(limit >= 40*ms && limit <= 80*ms);
    std::size_t count;
    while (std::cin >> count) {
        ensure(count > 0 && count < 1000000);
        std::vector<Durations> slots(count);
        for (auto& s : slots) ensure(static_cast<bool>(std::cin >> s.primary >> s.fallback));
        replay(slots, policy, limit, mode != "skip_busy");
    }
    return std::cin.eof() && std::cout.good() ? 0 : 1;
}
