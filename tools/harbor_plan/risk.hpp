#pragma once

#include "../confluence_rt/joint.hpp"
#include "bank.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>

namespace harbor {
using confluence::Projection;
using confluence::Scenario;

inline auto components(const Scenario& s) noexcept {
    const double jump=std::max(0.,s.peak-.95);
    return std::array{s.rms*s.rms,.55*s.capture*s.capture,4.*s.wrench*s.wrench,
                      .08*s.work,6.*jump*jump,.4*s.delta*s.delta};
}

inline bool valid(const Projection& p) noexcept {
    if(!p.valid || !(p.support>=0.) || !(p.duty>=0. && p.duty<=1.)) return false;
    for(double x:{p.support,p.edge,p.tilt,p.height,p.rise})
        if(!std::isfinite(x)) return false;
    for(const auto& s:p.trial)
        for(double x:{s.clearance,s.rms,s.capture,s.wrench,s.work,s.peak,s.delta})
            if(!std::isfinite(x)) return false;
    return true;
}

// Component weights can vary independently inside a box and must
// remain shared by the two actions. The minimum is at a box vertex.
inline double gain(const Projection& a,const Projection& b) noexcept {
    double g=std::numeric_limits<double>::infinity();
    for(unsigned j=0;j<3;++j){
        const auto ref=components(a.trial[j]), alt=components(b.trial[j]);
        double sum=0., span=0.;
        for(unsigned i=0;i<ref.size();++i){
            const double diff=ref[i]-alt[i];
            sum+=diff;span+=std::abs(diff);
        }
        const double v=sum-ambiguity*span;
        if(!std::isfinite(v)) return -std::numeric_limits<double>::infinity();
        g=std::min(g,v);
    }
    return g;
}

inline double upper(const Projection& a,const Projection& b,bridge::Estimate e) noexcept {
    const auto& x=a.trial[1];
    const auto& y=b.trial[1];
    const double raw[]{a.support,a.duty,a.tilt,a.height,1000.*a.edge,
                       double(e.hi-e.lo),double(e.holds),double(e.recent),double(e.last),
                       x.rms,x.capture,x.wrench,y.rms-x.rms,y.delta-x.delta,b.rise-a.rise};
    static_assert(std::size(raw)==std::size(scales) && std::size(raw)+2==std::size(bank[0]));
    std::array<double,std::size(bank)> values{};
    static_assert(rank>=1 && rank<=values.size());
    for(unsigned i=0;i<values.size();++i){
        const auto& beta=bank[i];
        double score=beta[0];
        for(unsigned j=0;j<std::size(raw);++j)
            score+=beta[j+1]*(raw[j]/scales[j]);
        score+=beta[std::size(raw)+1];
        if(!std::isfinite(score)) return std::numeric_limits<double>::infinity();
        values[i]=score;
    }
    std::sort(values.begin(),values.end());
    return values[rank-1];
}

inline bool admit(const Projection& a,const Projection& b,bridge::Estimate e) noexcept {
    if(!confluence::active(e) || !valid(a) || !valid(b)) return false;
    const auto d=confluence::compare(a,b,e,false);
    return a.support<.35 && a.duty>=.10 && a.duty<.50 &&
           d.average < -1.5 && d.clearLoss<=.10 && d.supportLoss<=0. &&
           gain(a,b)>margin && upper(a,b,e)<=limit;
}
} // namespace harbor
