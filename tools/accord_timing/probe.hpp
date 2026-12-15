#pragma once

#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <ctime>
#include <optional>

namespace accord_timing {

// Only in the temporary probe executable. Log outside both timed intervals.
struct Timer {
    const int &tested, &selected, &requests;
    int hits{};
    using Clock = std::chrono::steady_clock;
    static long long thread_ns() noexcept {
        timespec ts{};
        if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts)!=0)std::abort();
        return 1000000000LL*ts.tv_sec+ts.tv_nsec;
    }
    const long long cpu=thread_ns();
    const Clock::time_point start=Clock::now();
    ~Timer() {
        const auto wall=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        const long long used=thread_ns()-cpu;
        auto* f=std::fopen(std::getenv("ACCORD_SEARCH_LOG"),"a");
        if(!f)std::abort();
        if(std::fprintf(f,"%d %d %d %d %lld %lld\n",tested,selected,requests,hits,
                        static_cast<long long>(wall),used)<0)std::abort();
        if(std::fclose(f)!=0)std::abort();
    }
};

// Two recently distinct paths per scenario. A new memo is constructed inside
// each individual tr.search call. Neither pose nor packet state crosses calls.
struct Memo {
    using Bits=std::uint64_t;
    using Key=std::array<Bits,11>;
    struct Slot {
        Key key;
        std::optional<accord::Installed> response;
    };
    std::array<Slot,4> slots;
    std::array<unsigned,2> next{};

    static Key key(double knee,double bus,double rise,const accord::Installed::Path& path,
                   bool dual,double mix) noexcept {
        Key k{};
        for(int i=0;i<6;++i)k[i]=std::bit_cast<Bits>(path[i]);
        k[6]=std::bit_cast<Bits>(rise);
        k[7]=std::bit_cast<Bits>(mix);
        k[8]=std::bit_cast<Bits>(knee);
        k[9]=std::bit_cast<Bits>(bus);
        k[10]=dual;
        return k;
    }

    const accord::Installed& get(double knee,double bus,double rise,const accord::Installed::Path& path,
                                  bool dual,double mix,int scenario,double center,int& hits) noexcept {
        if(scenario<0 || scenario>1)std::abort();
        const auto k=key(knee,bus,rise,path,dual,mix);
        const int offset=2*scenario;
        // Every solve samples Installed through 200 ms. No later sweep is
        // allowed to extend its state beyond that point on the reuse path.
        const bool bounded=center+.024<=pact::Rollout::dt*pact::Rollout::steps;
        if(bounded)for(int j=0;j<2;++j){
            const auto& slot=slots[offset+j];
            if(slot.response && slot.key==k){
                ++hits;
                return *slot.response;
            }
        }
        auto& slot=slots[offset+(next[scenario]++%2)];
        slot.key=k;
        auto& response=slot.response.emplace(knee,bus,rise,path);
        response.configure(dual,mix,scenario==1);
        return response;
    }
};

} // namespace accord_timing
