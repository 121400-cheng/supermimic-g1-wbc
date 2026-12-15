#pragma once
#include "landing_weights.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace landing {

// Sender-relative, in the current pelvis heading frame. Positive left and up.
struct Estimate {
    double dy_m{}, dz_m{}, tilt_rad{}, risk{1.};
};

class Forecast {
    using Frame = std::array<double,26>;
    std::array<Frame,60> history_{};
    std::array<std::array<double,4>,9> result_{};
    double median_{};
    int head_{}, phase_{};
    bool ready_{};

    template<std::size_t N,std::size_t M>
    static auto layer(const std::array<double,N>& x,
                      const double (&w)[M*N], const double (&b)[M]) noexcept {
        std::array<double,M> y{};
        for (std::size_t j=0;j<M;++j) {
            double a=b[j];
            for (std::size_t i=0;i<N;++i) a+=w[j*N+i]*x[i];
            y[j]=M==36 ? a : a/(1.+std::exp(-std::clamp(a,-60.,60.)));
        }
        return y;
    }

    static double scan(const std::array<float,116>& x) noexcept {
        std::array<float,63> hits{};
        int n=0;
        for (int j=46;j<109;++j)
            if (std::abs(double(x[j]))<.18) hits[n++]=x[j];
        if (n<9) return 0.;
        std::sort(hits.begin(),hits.begin()+n);
        return hits[n/2];
    }
public:
    void reset() noexcept { *this=Forecast{}; }

    // Call once per 2 ms, including during quiet periods between alerts.
    void step(const std::array<float,116>& x) noexcept {
        using namespace weights;
        for (float a:x) if (!std::isfinite(a)) {reset(); return;}
        if (!phase_) median_=scan(x);
        phase_=(phase_+1)%10;
        Frame frame{};
        std::copy_n(x.begin(),24,frame.begin());
        frame[24]=x[40];
        frame[25]=median_;
        if (!ready_) {history_.fill(frame); ready_=true;}
        std::array<double,46+26*3+3> f{};
        static_assert(std::size(mean)==f.size() && std::size(scale)==f.size());
        int j=0;
        auto add=[&](double v) {
            f[j]=std::clamp((v-mean[j])/scale[j],-5.,5.);
            ++j;
        };
        for (int i=0;i<24;++i) add(x[i]);
        for (int i=0;i<12;++i) add(double(x[i+24])-x[i]);
        for (int i=36;i<43;++i) add(x[i]);
        add(x[111]); add(x[115]); add(median_);
        for (int lag:{10,30,60}) {
            const auto& old=history_[(head_+60-lag)%60];
            for (std::size_t i=0;i<frame.size();++i) add(frame[i]-old[i]);
        }
        const bool visible=x[109]<x[110];
        for(int i=109;i<111;++i) add(visible ? std::clamp(double(x[i]),-1.,1.) : 0.);
        add(visible ? 1. : 0.);
        history_[head_]=frame;
        head_=(head_+1)%60;
        const auto first=layer(f,w0,b0);
        const auto second=layer(first,w1,b1);
        const auto prediction=layer(second,w2,b2);
        static_assert(std::size(knots)==9 && std::size(units)==3 && std::size(b2)==36);
        double risk=0.;
        for (std::size_t i=0;i<result_.size();++i){
            for(int j=0;j<3;++j){
                const double value=prediction[i*4+j]*units[j];
                result_[i][j]=std::clamp(value,j==2 ? 0. : -.5,j==2 ? 1.6 : .5);
            }
            const double logit=prediction[i*4+3]/temperature;
            risk=std::max(risk,1./(1.+std::exp(-std::clamp(logit,-60.,60.))));
            result_[i][3]=risk;
        }
    }

    // seconds from this sender tick, e.g. (warning ETA in ms + 300) * .001.
    // No extrapolation outside the fitted interval, 160 to 760 ms.
    Estimate predict(double seconds) const noexcept {
        if(!ready_ || !std::isfinite(seconds) || seconds<0.) return {};
        using weights::knots;
        const double t=std::clamp(seconds*1000.,knots[0],knots[8]);
        int hi=1;
        while(hi<8 && t>knots[hi]) ++hi;
        const double fraction=(t-knots[hi-1])/(knots[hi]-knots[hi-1]);
        auto get=[&](int j){return std::lerp(result_[hi-1][j],result_[hi][j],fraction);};
        return {get(0),get(1),get(2),get(3)};
    }
};
} // namespace landing
