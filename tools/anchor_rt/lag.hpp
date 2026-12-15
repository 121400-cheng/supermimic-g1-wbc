#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace anchor {

// Estimate excess command transport from the phase of a historical response.
// Local clock: one call per 2 ms. No acknowledgements or transport metadata.
class Lag {
    using Joint = std::array<double,12>;
    using Packet = std::array<float,116>;
    struct Frame { Joint target{}, velocity{}; };
    std::array<Frame,32> ring_{};
    std::array<double,8> mean_{};
    int head_{}, stable_{}, samples_{}, age_{-1}, quiet_{};
    double bus_{}, extra_{};
    const Frame& past(int ticks) const noexcept { return ring_[(head_+32-ticks)%32]; }

    void observe(int offset) noexcept {
        // Compare adjacent *sent* commands, even if the inference queue moved
        // the transition off the nominal 20 ms policy grid.
        const auto& now=past(offset).target;
        const auto& prev=past(offset+1).target;
        Joint delta{};
        double power=0.;
        for(int j=0;j<12;++j) {
            delta[j]=now[j]-prev[j];
            power+=delta[j]*delta[j];
        }
        if(power<=.0025)return;
        quiet_=0;
        samples_=std::min(samples_+1,32);
        for(int i=0;i<8;++i) {
            const auto& a=past(7-i).velocity;
            const auto& b=past(8-i).velocity;
            const auto& c=past(9-i).velocity;
            double signal=0.;
            for(int j=0;j<12;++j)
                signal+=delta[j]*std::clamp(a[j]-2*b[j]+c[j],-2.,2.);
            mean_[i]+=(std::clamp(signal/power,-.9,.9)-mean_[i])/samples_;
        }
        if(samples_<24)return;
        // Pooled, clipped velocity second differences at 0..22 ms from the
        // sent target on historical Cadence relay_s1, nominal 8 ms transport.
        // Match the *shift*, leaving the original motor pole inside the template.
        constexpr double base[]{-.1114,-.1264,-.1081,-.0888,-.0637,.4665,
                                 .2488,.0518,-.0634,-.1296,-.1464,-.1470};
        std::array<double,5> score{};
        int best=0;
        for(int k=0;k<5;++k) {
            double norm=0.;
            for(int i=0;i<8;++i) {
                const double v=base[4+i-k];
                score[k]+=v*mean_[i];
                norm+=v*v;
            }
            score[k]/=std::sqrt(norm);
            if(score[k]>score[best])best=k;
        }
        double target=0.;
        if(best!=0 && score[best]>.145 && score[best]-score[0]>.05) {
            const double l=score[best-1], r=best<4?score[best+1]:l;
            const double d=2*score[best]-l-r;
            const double fraction=d>1e-6 ? std::clamp(.5*(r-l)/d,-.5,.5):0.;
            target=std::clamp(2.*(best+fraction),0.,6.);
        }
        extra_+=std::clamp(target-extra_,-.5,.5);
    }
public:
    void reset() noexcept { *this=Lag{}; }
    double step(const Packet& x,double bus) noexcept {
        if(!(bus>0. && bus<=20.)) {reset(); return bus>20. ? 20.:0.;}
        if(!(x[112]==1.f && x[111]>=0 && x[111]<=20. && x[115]>=0 &&
             x[115]+bus<60. && x[111]+bus<=32.)) {reset();return bus;}
        for(int j=0;j<36;++j)if(!std::isfinite(x[j])) {reset();return bus;}
        const int age=int(x[111]*.5+.5);
        if(std::abs(2*age-x[111])>.1) {reset();return bus;}
        if(age!=age_ || bus_!=bus || ++quiet_>100)reset();
        age_=age;
        bus_=bus;
        head_=(head_+1)%32;
        for(int j=0;j<12;++j) {
            ring_[head_].velocity[j]=x[j+12];
            ring_[head_].target[j]=x[j+24];
        }
        stable_=std::min(stable_+1,32);
        const int offset=age+int(.5*bus+.5)+7;
        if(stable_>=offset+2)observe(offset);
        // Policy age already includes inference queueing. It gates stale
        // commands but must not be added again to the actuator budget.
        return std::min(20.,bus+extra_);
    }
};

} // namespace anchor
