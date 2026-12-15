#pragma once
#include "body_weights.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace anchor {

// Predict the world-up direction expressed in pelvis coordinates and
// stable load-bearing contact on each side from the current sender packet.
class Body {
    using Frame = std::array<double,26>;
    using Direction=std::array<double,3>;
    using Estimate=std::array<double,5>;
    std::array<Frame,60> history_{};
    Direction start_{0.,0.,1.};
    std::array<Estimate,8> result_{};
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
            y[j]=M==40 ? a : a/(1.+std::exp(-std::clamp(a,-60.,60.)));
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
    void reset() noexcept { *this=Body{}; }

    // Call once per 2 ms, including during quiet periods between alerts.
    void step(const std::array<float,116>& x) noexcept {
        using namespace body_weights;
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
        const auto prediction=layer(second,w2,b2);
        for(int j=0;j<3;++j) start_[j]=-double(x[39+j]);
        for (std::size_t i=0;i<result_.size();++i){
            for(int j=0;j<3;++j){
                const double delta=prediction[i*5+j]*knots[i]*.001*gain;
                result_[i][j]=start_[j]+std::clamp(delta,-.20,.20);
            }
            for(int j=3;j<5;++j){
                const double logit=prediction[i*5+j]/temperature;
                result_[i][j]=1./(1.+std::exp(-std::clamp(logit,-60.,60.)));
            }
        }
    }

private:
    double estimate(int axis,double seconds) const noexcept {
        const double t=std::max(0.,seconds*1000.);
        double left=0.;
        double value=axis<3 ? start_[axis] : result_[0][axis];
        for(std::size_t i=0;i<result_.size();++i){
            const double right=body_weights::knots[i];
            if(t<=right)
                return std::lerp(value,result_[i][axis],(t-left)/(right-left));
            left=right;
            value=result_[i][axis];
        }
        return value;
    }
public:
    Direction up(double seconds) const noexcept {
        if(!ready_ || !std::isfinite(seconds)) return {0.,0.,1.};
        Direction y{};
        for (int j=0;j<3;++j) y[j]=estimate(j,seconds);
        const double n=std::hypot(y[0],y[1],y[2]);
        if(!(n>.5) || !std::isfinite(n)) return {0.,0.,1.};
        for (auto& v:y) v/=n;
        return y;
    }
    double support(int side,double seconds) const noexcept {
        if(!ready_ || !std::isfinite(seconds) || seconds<0. || side<0 || side>1) return 0.;
        return std::clamp(estimate(3+side,seconds),0.,1.);
    }
};
} // namespace anchor
