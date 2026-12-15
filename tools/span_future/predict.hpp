#pragma once
#include "weights.hpp"
#include <array>
#include <algorithm>
#include <cmath>
namespace span::future {
using Displacement=std::array<double,13>;
inline Displacement predict(const std::array<float,116>& x,double seconds) noexcept {
    // Interpolate between trained knots. Inputs are measured or already in
    // the current command. No contact flags, simulator pose or future samples.
    Displacement y{};
    const double h=std::clamp((seconds-.04)/.04,0.,2.);
    const int start=h>=1.?1:0;
    for(int i=start;i<=start+1;i++){
        const double alpha=1.-std::abs(h-i);
        Displacement z{};
        std::copy_n(bias[i],13,z.begin());
        for(int j=0;j<45;j++){
            const int k=j<43?j:(j==43?111:115);
            const auto v=std::clamp((x[k]-mean[i][j])/scale[i][j],-4.,4.);
            for(int d=0;d<13;d++)z[d]+=weight[i][13*j+d]*v;
        }
        for(int j=0;j<13;++j)y[j]+=alpha*z[j];
    }
    for(int j=0;j<12;++j){
        const auto prior=std::clamp((.001*x[111]+.70*seconds)*x[12+j],-.36,.36);
        y[j]=std::clamp(prior+.8*std::clamp(y[j]-prior,-.30,.30),-.60,.60);
    }
    y[12]=std::clamp(y[12],-.045,.045);
    return y;
}
} // namespace span::future
