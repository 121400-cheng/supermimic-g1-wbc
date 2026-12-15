#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>

namespace bridge {
// Age is sampled at installation, including repeats. A separate fixed-delay
// return path makes tick k-4 the newest observation available at tick k.
struct Estimate {
    int lo{-1},hi{-1},holds{},recent{},last{-1};
    bool valid() const noexcept { return lo>=0 && hi>=lo && hi<=24; }
};
class History {
    struct Sample { uint64_t tick{},seq{}; int age{-1}; };
    std::array<Sample,32> ring_{};
public:
    void reset() noexcept { *this=History{}; }
    void receive(uint64_t tick,uint64_t seq,int age) noexcept {
        ring_[tick%ring_.size()]={tick,seq,age};
    }
    Estimate read(uint64_t tick) const noexcept {
        if(tick<20)return {};
        std::array<int,16> ages{};
        uint64_t prev=0;
        Estimate e;
        for(int j=0;j<=16;++j){
            const uint64_t k=tick-20+j;
            const auto& a=ring_[k%ring_.size()];
            if(a.tick!=k || !a.seq || a.seq>k+1 || a.seq<prev ||
               k+1-a.seq>12 || a.age!=int(2*(k+1-a.seq)))return {};
            if(j){
                ages[j-1]=a.age;
                if(prev==a.seq){++e.holds;if(j>12)++e.recent;}
            }
            prev=a.seq;
        }
        e.last=ages.back();
        std::sort(ages.begin(),ages.end());
        e.lo=ages[1];e.hi=ages[14];
        return e;
    }
};

enum class Mode { base, trim, gate, cap, both, mixed, drive, worker };
inline Mode mode(std::string_view name) noexcept {
    if(name=="brtrim")return Mode::trim;
    if(name=="brgate")return Mode::gate;
    if(name=="brcap")return Mode::cap;
    if(name=="bridge")return Mode::both;
    if(name=="brmix")return Mode::mixed;
    if(name=="brdrive")return Mode::drive;
    if(name=="brworker")return Mode::worker;
    return Mode::base;
}
struct Choice { int lead{}; bool feedback{},alternate{}; };
inline Choice choose(Mode m,Estimate e,int configured=6,bool feedback=true) noexcept {
    if(m==Mode::base)return {configured,feedback,false};
    if(m==Mode::drive)return {6,true,true};
    if(!e.valid())return {};
    // Trim the time advance by the observed arrival spread. One isolated
    // uptick must not switch off feedback. Changes are latched per plan.
    const int spread=e.hi-e.lo;
    const int lead=std::max(0,6-spread);
    const bool burst=spread>=6 && e.holds>=4 && (e.recent>=2 || e.last>=e.hi);
    if(m==Mode::cap)return {std::clamp(20-e.hi,0,6),true,false};
    if(m==Mode::trim || m==Mode::worker)return {lead,true,false};
    if(m==Mode::mixed)return {lead,true,spread>0};
    if(m==Mode::gate)return {6,!burst,false};
    return {lead,!burst,false};
}
} // namespace bridge
