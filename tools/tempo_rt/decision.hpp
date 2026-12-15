#pragma once
#include <algorithm>
#include <cmath>

namespace tempo {
// Plan-level latch, independent of the number of preview events or solver rejects.
struct Choice {
    int number{};
    bool hold{},limited{};
    void start(bool guard,bool smooth,double fore_mm,double drift_mm,
               double tilt_rad,double risk) noexcept {
        ++number;
        hold=guard && number==1 && fore_mm<0. &&
             (std::abs(drift_mm)>=60. || tilt_rad>=.24 || risk>=.20);
        limited=smooth && !hold;
    }
};

template<class Estimate>
double cost(const Estimate& mid,const Estimate& far) noexcept {
    // Demand two horizons of evidence. Only increase the pull-back penalty
    // when forward travel is already at risk and support or speed is weak.
    const double lag=std::min(mid.slow,far.slow);
    const double vulnerability=std::max({1.-mid.support,far.risk,
                                          std::clamp((.70-mid.vx_mps)/.25,0.,1.)});
    if(!std::isfinite(lag+vulnerability))return 0.;
    return std::clamp((lag-.25)/.50,0.,1.)*std::clamp(vulnerability,0.,1.);
}
} // namespace tempo
