#pragma once
#include "../bridge_rt/return.hpp"

namespace bridge {
// A full six milliseconds of planning advance plus a 14 ms old packet
// reaches the model's 20 ms horizon. Require simultaneous evidence of a
// burst and broad age dispersion before discounting the planning advance.
inline Choice conditional(Estimate e) noexcept {
    if(!e.valid())return {};
    if(e.hi-e.lo>=6 && e.last>=14 && e.recent>=2)return {0,true,false};
    return {6,true,false};
}
} // namespace bridge
