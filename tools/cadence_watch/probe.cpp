#include "watch.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <semaphore>
#include <string>
#include <thread>
#include <vector>
using namespace cadence;

struct Event { Time wall, seen; Stamp stamp; };

static void replay(Time reserve, Time period, Time phase, Time end, Time mask_from, Time mask_to, size_t count) {
    Watch w(reserve);
    std::vector<Time> ids;
    Time previous{}, next=phase, stop{}, polls{}, rejected{};
    bool stopped=false;
    const auto poll_until = [&](Time until){
        while (period && next<=until && !stopped) {
            const auto now=next;
            next+=period;
            if (mask_from<=now && now<mask_to) continue;
            ++polls;
            if (w.update(now)==Verdict::damp) { stopped=true; stop=now; }
        }
    };
    for(size_t i=0;i<count;++i) {
        Event e{};
        auto& p=e.stamp;
        if (!(std::cin >> e.wall >> e.seen >> p.packet >> p.policy >> p.source >> p.sent)
            || e.wall<previous || e.wall>end) throw std::invalid_argument("Invalid replay wall time");
        previous=e.wall;
        if (stopped) continue;
        poll_until(e.wall); // watchdog wins ties
        if (stopped) continue;
        const auto v=w.update(e.seen,&p);
        if (v==Verdict::damp) { stopped=true; stop=e.wall; }
        if (v==Verdict::reject) ++rejected;
        if (v==Verdict::accept) ids.push_back(i);
    }
    poll_until(end);
    std::cout << w.reason() << ' ' << stop << ' ' << polls << ' ' << rejected;
    for(auto i:ids) std::cout << ' ' << i;
    std::cout << '\n';
}

// Actual host monotonic stamps. The producer sleeps after publishing a
// synthetic command aged 16 ms. The independent receiver keeps polling.
static void threaded() {
    using Clock=std::chrono::steady_clock;
    const auto now=[]() -> Time {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    };
    for (int trial=0;trial<5;++trial) {
        std::binary_semaphore ready(0), go(0);
        Time origin{}, trip{}, finished{};
        std::vector<Time> stamps;
        stamps.reserve(128);
        Stamp command{};
        Watch watch;
        std::thread receiver([&]{
            ready.release();
            go.acquire();
            for (unsigned i=0;i<300;++i) {
                if (i) std::this_thread::sleep_until(Clock::time_point(std::chrono::nanoseconds(origin+i*ms)));
                const auto t=now();
                stamps.push_back(t-origin);
                if (watch.update(t,i==0 ? &command : nullptr)==Verdict::damp) {
                    trip=t;
                    break;
                }
            }
        });
        ready.acquire();
        origin=now();
        command={1,1,origin-16*ms,origin};
        go.release();
        std::this_thread::sleep_for(std::chrono::milliseconds(85));
        finished=now();
        receiver.join();
        if (!trip) throw std::runtime_error("Watch did not expire");
        std::cout << watch.reason() << ' ' << trip-origin << ' ' << finished-origin;
        for (const auto t:stamps) std::cout << ' ' << t;
        std::cout << '\n';
    }
}

int main(int argc,char** argv) {
    if (argc==2 && std::string(argv[1])=="--thread") { threaded(); return 0; }
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Time reserve, period, phase, end, mask_from, mask_to;
    size_t count;
    while (std::cin >> reserve >> period >> phase >> end >> mask_from >> mask_to >> count) {
        if (end>600'000*ms || (period && (phase>=period || period<10'000 || period>end)) ||
            mask_from>mask_to || count>500'000) throw std::invalid_argument("Bad receiver clock");
        replay(reserve,period,phase,end,mask_from,mask_to,count);
    }
    return !std::cin.eof();
}
