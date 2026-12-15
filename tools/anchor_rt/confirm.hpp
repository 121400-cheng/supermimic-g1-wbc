#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace anchor {
enum class Gate {quiet, ready, absent, opposite, stale, inconsistent, terrain, late, rapid};
struct Telemetry {
    int preview{-1}, preview_epoch{}, gate{}, prime_age{}, use_warm{}, veto{};
    float discrepancy{}, lag_ms{}, used_ms{}, load_p{}, tilt_change{}, peak_speed{};
    float prep_mm{}, prime_eta{};
};
struct Seed {
    std::array<double,6> path{};
    int foot{-1}, epoch{};
    std::uint64_t tick{};
    float eta{};
    void clear() noexcept {*this=Seed{};}
    Gate check(std::uint64_t now, int side, double remaining, double bus,
               int marker, const std::array<float,116>& x, Telemetry& e) const noexcept {
        if(foot<0 || now<tick)return Gate::absent;
        e.prime_age=int(std::min<std::uint64_t>(now-tick,5000))*2;
        e.prime_eta=eta;
        e.discrepancy=float(remaining+e.prime_age-eta);
        if(foot!=side)return Gate::opposite;
        if(e.prime_age<8 || e.prime_age>110)return Gate::stale;
        if(std::abs(e.discrepancy)>24.)return Gate::inconsistent;
        if(marker!=epoch || epoch<=0)return Gate::terrain;
        if(!(remaining-bus>=40 && x[115]+bus<60))return Gate::late;
        for(int j:{0,3,4})e.peak_speed=std::max(e.peak_speed,std::abs(x[12+6*side+j]));
        if(!(e.peak_speed<11.f))return Gate::rapid;
        return Gate::ready;
    }
};
} // namespace anchor
