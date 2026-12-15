#pragma once
#include <algorithm>
#include <cmath>

namespace pulse {
// Engineering tolerances for the additional SIL ablation. These are not
// calibrated sensor uncertainties. Reject NaN as well as excessive changes.
template<class Surface,class Packet>
int mismatch(const Surface& current,const Surface& old,
             const Packet& now,const Packet& then,double travel) noexcept {
    if(!(std::abs(current.left+travel-old.left)<=.055 &&
         std::abs(current.right+travel-old.right)<=.055))return 1;
    if(!(std::abs(current.deck-old.deck)<=.020))return 2;
    for(int j=0;j<12;j++)if(!(std::abs(now[j]-then[j])<=.18))return 3;
    for(int j=39;j<42;j++)if(!(std::abs(now[j]-then[j])<=.06))return 4;
    return 0;
}
}
