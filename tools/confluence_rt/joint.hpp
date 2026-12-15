#pragma once
#include "../bridge_rt/return.hpp"
#include <cmath>
#include <array>
#include <string_view>

namespace confluence {
// A fixed admission delay is distinct from the transport scenarios.
// The model clock is indexed by the sample used to request the plan.
struct Scenario {
    double clearance{},rms{},capture{},wrench{},work{},peak{},delta{};
};
struct Projection {
    std::array<Scenario,3> trial{};
    double edge{},support{},height{},tilt{},duty{},rise{};
    bool valid{};
};
enum class Mode { off, reference, zero, half, nominal, joint, drive, both, worker };
inline Mode mode(std::string_view key) noexcept {
    if(key=="cfbase")return Mode::reference;
    if(key=="cfzero")return Mode::zero;
    if(key=="cfhalf")return Mode::half;
    if(key=="cfnom")return Mode::nominal;
    if(key=="cfjoint")return Mode::joint;
    if(key=="cfdrive")return Mode::drive;
    if(key=="cfboth")return Mode::both;
    if(key=="cfworker")return Mode::worker;
    return Mode::off;
}
inline bool active(bridge::Estimate a) noexcept {
    return a.valid() && a.hi<=20 && a.hi-a.lo>=4 && a.holds>=2 &&
           a.holds<=16 && a.recent>=0 && a.recent<=4 && a.recent<=a.holds &&
           a.last>=0 && a.last<=24;
}
inline double cost(Scenario x) noexcept {
    const double jump=std::max(0.,x.peak-.95);
    return x.rms*x.rms+.55*x.capture*x.capture+4*x.wrench*x.wrench+
            .08*x.work+6*jump*jump+.40*x.delta*x.delta;
}
struct Decision {
    // Compare an alternative against the reference evaluated at the SAME
    // possible arrivals. Never use data from the future installed command.
    double average{},worst{},clearLoss{},supportLoss{};
    bool accept{};
};
inline Decision compare(const Projection& a,const Projection& b,bridge::Estimate e,bool nominal) noexcept {
    if(!active(e) || !a.valid || !b.valid)return {};
    Decision d{};
    d.worst=-1e20;
    const double stress=std::clamp(.5*e.holds/16.+.5*e.recent/4.,.10,.75);
    const double weights[]{.5*(1.-stress),.5*(1.-stress),stress};
    for(int i=0;i<3;++i){
        if(nominal && i!=1)continue;
        const auto x=a.trial[i],y=b.trial[i];
        const double diff=cost(y)-cost(x);
        if(!std::isfinite(diff) || !std::isfinite(x.clearance) || !std::isfinite(y.clearance))return {};
        d.average+=diff*(nominal?1.:weights[i]);d.worst=std::max(d.worst,diff);
        d.clearLoss=std::max(d.clearLoss,x.clearance-y.clearance);
        d.supportLoss=std::max(d.supportLoss,y.wrench-std::max(1.,x.wrench));
    }
    d.accept=d.average<-.01 && d.worst<=.05 && d.clearLoss<=.05 && d.supportLoss<=0.;
    return d;
}
} // namespace confluence
