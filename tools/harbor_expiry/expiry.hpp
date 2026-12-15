#pragma once
#include "../harbor_handoff/grant.hpp"

namespace handoff {
// Reuse the exact entry, first slope and warning. Only the lifetime
// changes. A lost vote consumes the permission for the rest of the plan.
struct Expiring : Transfer {
    bool withdrawn{};
    double advance(double p,bool actuate,std::string_view mode,bool valid_window) noexcept {
        if(mode!="hexpire")return Transfer::advance(p,actuate,mode,valid_window);
        if(!std::isfinite(p) || p<0. || p>1.) {
            *this={};
            return 1.;
        }
        if(!granted || (!withdrawn && valid_window && p>=.50))
            return Transfer::advance(p,actuate,"hpersist",valid_window);
        withdrawn=true;
        ramp=std::max(0,ramp-1);
        if(!actuate || !ramp)return 1.;
        const double u=ramp/12.;
        return 1.-.20*u*u*(3.-2.*u);
    }
};
} // namespace handoff
