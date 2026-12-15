#pragma once
#include "vertical_weights.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace tide {

// Displacement of the pelvis in world z from the sender tick. All inputs are
// delayed measurements and the current policy command, never simulator pose.
class Vertical {
    using Frame = std::array<double,26>;
    using Estimates = std::array<double,7>;
    std::array<Frame,60> history_{};
    Estimates dz_{};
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
            y[j]=M==7 ? a : a/(1.+std::exp(-std::clamp(a,-60.,60.)));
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
    void reset() noexcept { *this=Vertical{}; }

    // Call once per 2 ms, including during quiet periods between alerts.
    void update(const std::array<float,116>& x) noexcept {
        using namespace weights;
        for (float a:x) if (!std::isfinite(a)) {reset(); return;}
        if (!phase_) median_=scan(x);
        phase_=(phase_+1)%10;
        Frame frame{};
        std::copy_n(x.begin(),24,frame.begin());
        frame[24]=x[40];
        frame[25]=median_;
        if (!ready_) {history_.fill(frame); ready_=true;}
        std::array<double,46+26*3> f{};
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
        history_[head_]=frame;
        head_=(head_+1)%60;
        const auto first=layer(f,w0,b0);
        const auto second=layer(first,w1,b1);
        const auto velocity=layer(second,w2,b2);
        for (std::size_t i=0;i<dz_.size();++i)
            dz_[i]=.001*std::clamp(velocity[i]*knots[i]*gain,-limit,limit);
    }

    // Signed metres, up positive. Anchor the first segment at the origin
    // and hold the last knot past 136 ms. Repeated queries are read-only.
    double predict(double seconds) const noexcept {
        if (!ready_ || !std::isfinite(seconds) || seconds<=0.) return 0.;
        const double t=1000.*seconds;
        double left=0.,z=0.;
        for (std::size_t i=0;i<dz_.size();++i) {
            const double right=weights::knots[i];
            if (t<=right) return z+(dz_[i]-z)*((t-left)/(right-left));
            left=right;
            z=dz_[i];
        }
        return dz_.back();
    }
};
} // namespace tide
