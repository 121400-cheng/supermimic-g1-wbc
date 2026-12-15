#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace landing {
// Missing evidence alone permits reconsideration. A conflicting preview,
// old policy or malformed packet must never be reinterpreted as permission.
inline bool recover(const std::array<float,116>& x, int foot, double eta,
                    double bus, bool allowed, bool absent) noexcept {
    if(!allowed || !absent || (foot!=0 && foot!=1) || x[112]!=1.f ||
       !(bus>=0. && bus<=20. && eta<=120. && eta-bus>=46. &&
         x[111]>=0.f && x[111]<=16.f && x[115]>=0.f && x[115]+bus<50. &&
         x[41]<-.94f && std::abs(x[36])<2.5f && std::abs(x[37])<2.5f))return false;
    for(float v:x)if(!std::isfinite(v))return false;
    for(int j : {0,3,4})if(std::abs(x[foot*6+12+j])>=11.f)return false;
    return true; // Still subject to the live lip lock, IK and torque guards.
}

template<class Model>
double caution(const Model& f,double eta, double& dy,double& tilt,double& risk) noexcept {
    const auto near=f.predict((eta+120.)*.001);
    const auto mid=f.predict((eta+300.)*.001);
    const auto late=f.predict((eta+600.)*.001);
    dy=1000.*late.dy_m;
    tilt=late.tilt_rad;
    risk=late.risk;
    const double risk_level=std::max({double(near.risk),double(mid.risk),.6*late.risk});
    const double sway=std::max({std::abs(near.dy_m)/.045,std::abs(mid.dy_m)/.075,std::abs(late.dy_m)/.120});
    const double drop=std::max({-near.dz_m/.070,-mid.dz_m/.095,-late.dz_m/.12});
    const double lean=std::max({near.tilt_rad/.28,mid.tilt_rad/.35,late.tilt_rad/.43});
    return std::clamp(std::max({risk_level*2.,sway,drop,lean})-.40,0.,1.);
}
} // namespace landing
