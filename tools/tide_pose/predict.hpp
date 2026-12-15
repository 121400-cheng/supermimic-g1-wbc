#pragma once
#include "weights.hpp"
#include <array>
#include <algorithm>
#include <cmath>

namespace tide::pose {
template<std::size_t N,std::size_t M>
inline auto layer(const std::array<double,N>& x,const double (&w)[N*M],const double (&b)[M]) noexcept {
    std::array<double,M> out{};
    for(std::size_t i=0;i<M;i++){
        double a=b[i];
        for(std::size_t j=0;j<N;j++)a+=w[i*N+j]*x[j];
        out[i]=M==84?a:a/(1.+std::exp(-std::clamp(a,-60.,60.)));
    }
    return out;
}
inline auto predict(const std::array<double,124>& x,double seconds) noexcept {
    const auto raw=layer(layer(layer(x,w0,b0),w1,b1),w2,b2);
    std::array<double,12> d{};
    const double t=std::clamp(1000.*seconds,knots[0],knots[6]);
    int k=1;while(k<6 && knots[k]<t)++k;
    const double f=(t-knots[k-1])/(knots[k]-knots[k-1]);
    for(int j=0;j<12;j++){
        const auto value=[&](int h){return std::clamp(raw[12*h+j]*knots[h]*.01,-.60,.60);};
        d[j]=std::lerp(value(k-1),value(k),f);
    }
    return d;
}
} // namespace tide::pose
