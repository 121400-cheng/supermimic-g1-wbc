#pragma once
#include <algorithm>
#include <cmath>
#include <string_view>

namespace handoff {
// Keep Harbor's warning and actuation clocks distinct. This state belongs
// to a single authorized trajectory. Window::reset discards all of it.
struct Transfer {
    int streak{}, after{-1}, ramp{};
    bool latched{}, granted{};

    double advance(double p, bool actuate, std::string_view mode, bool in_window) noexcept {
        const bool watch=mode=="hwatch";
        if ((!watch && mode!="hblend" && mode!="hpersist" && mode!="hwait") ||
            !std::isfinite(p) || p<0. || p>1.) {
            *this={};
            return 1.;
        }
        if(in_window) {
            streak=p>=.5 ? std::min(13,streak+1) : 0;
            latched |= streak>=3;
            if(latched) after=std::min(10,after+1);
            const bool ready=mode=="hpersist" ? streak>=13 :
                             mode=="hwait" ? after>=10 : latched;
            granted |= ready && actuate && !watch;
        }
        if(!granted || !actuate || watch) return 1.;
        ramp=std::min(12,ramp+1);
        const double u=ramp/12.;
        return 1.-.20*u*u*(3.-2.*u);
    }
};
} // namespace handoff
