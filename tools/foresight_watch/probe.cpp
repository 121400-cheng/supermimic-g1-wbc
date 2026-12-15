#include "drive.hpp"

#include <chrono>
#include <iostream>
#include <semaphore>
#include <string>
#include <thread>
#include <vector>

using namespace foresight::watch;

static void replay(Time end, Time phase, Time period, Time masked, Time wake,
                   std::int64_t estimate, Time bound, std::size_t count) {
    Drive drive(estimate, bound);
    Time next=phase, previous=0, polls=0, rejected=0, trip=0;
    bool stopped=false;
    std::vector<std::size_t> accepted;
    const auto poll_until=[&](Time until){
        while(next<=until && !stopped) {
            const auto t=next;
            next+=period;
            if (t>=masked && t<wake) continue;
            ++polls;
            if (drive.poll(epoch+t)==Verdict::damp) {
                stopped=true;
                trip=t;
            }
        }
    };
    for (std::size_t i=0;i<count;++i) {
        Time t{};
        Stamp p{};
        if (!(std::cin>>t>>p.packet>>p.policy>>p.source>>p.sent) || t>end || t<previous)
            throw std::invalid_argument("Bad trace");
        previous=t;
        if (stopped) continue;
        poll_until(t);
        if (stopped) continue;
        const auto v=drive.poll(epoch+t,&p);
        if (v==Verdict::damp) {
            stopped=true;
            trip=t;
        } else if (v==Verdict::accept) accepted.push_back(i);
        else if (v==Verdict::reject) ++rejected;
    }
    poll_until(end);
    std::cout<<drive.reason()<<' '<<trip<<' '<<polls<<' '<<rejected;
    for(auto k:accepted) std::cout<<' '<<k;
    std::cout<<'\n';
}

// Measured concurrent trials, not a guarantee of real-time scheduling.
// The transport thread blocks for 85 ms while a third thread polls a locally
// latched stamp. No further publish is needed to observe expiry.
static void threaded(){
    using Clock=std::chrono::steady_clock;
    using NS=std::chrono::nanoseconds;
    for(int trial=0;trial<8;++trial) {
        std::binary_semaphore ready(0), go(0);
        Clock::time_point origin{};
        NS resume{};
        Drive drive(8'000'000);
        Stamp packet{};
        std::vector<Time> trace;
        trace.reserve(128);
        std::thread motor([&]{
            ready.release();
            go.acquire();
            for(unsigned k=0;k<240;++k){
                if (k) std::this_thread::sleep_until(origin+NS(k*ms));
                const auto elapsed=std::chrono::duration_cast<NS>(Clock::now()-origin).count();
                trace.push_back(elapsed);
                if (drive.poll(epoch+16*ms+elapsed,k ? nullptr : &packet)==Verdict::damp) break;
            }
        });
        ready.acquire();
        // +8.25 ms offset, original source at epoch, send 8 ms later.
        packet={1,1,epoch+8'250'000,epoch+16'250'800};
        origin=Clock::now();
        go.release();
        std::this_thread::sleep_for(NS(85*ms));
        resume=std::chrono::duration_cast<NS>(Clock::now()-origin);
        motor.join();
        std::cout<<drive.reason()<<' '<<resume.count();
        for(auto t:trace) std::cout<<' '<<t;
        std::cout<<'\n';
    }
}

int main(int argc,char**argv){
    if (argc==2 && std::string(argv[1])=="--thread") {threaded();return 0;}
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Time end{},phase{},period{},masked{},wake{},bound{};
    std::int64_t estimate{};
    std::size_t count{};
    while (std::cin>>end>>phase>>period>>masked>>wake>>estimate>>bound>>count) {
        if (end>10'000*ms || period<10'000 || period>2*ms || phase>=period || masked>wake || count>100'000)
            throw std::invalid_argument("Bad clock");
        replay(end,phase,period,masked,wake,estimate,bound,count);
    }
    return !std::cin.eof();
}
