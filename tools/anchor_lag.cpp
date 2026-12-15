// Compile as a separate shared object. The replay never passes simulator labels.
#include "anchor_rt/lag.hpp"

extern "C" void estimate(int n,const float* x,const double* bus,double* out) {
    anchor::Lag lag;
    lag.reset();
    for(int i=0;i<n;++i) {
        std::array<float,116> sample;
        std::copy_n(x+116*i,sample.size(),sample.begin());
        out[i]=lag.step(sample,bus[i]);
    }
}
