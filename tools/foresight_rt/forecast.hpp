#pragma once
#include "forecast_weights.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace foresight {
struct ForecastResult {
    std::array<float,2> scores{};
    int hit{-1};
};

// 500 Hz, current command and delayed proprioception only. The target is
// NEW wall contact 16..40 ms after sending, not the current contact state.
class Forecast {
    using Packet = std::array<float,116>;
    using LegVelocity = std::array<float,12>;
    std::array<LegVelocity,10> history_{};
    int head_{}, near_{}, previous_{-1}, cooldown_{};
    bool ready_{};

    static double sigmoid(double z) noexcept {
        return 1./(1.+std::exp(-std::clamp(z,-60.,60.)));
    }
    template <std::size_t M, std::size_t N>
    static auto layer(int model, const std::array<double,N>& input,
                      const double (&weight)[forecast_weights::members*M*N],
                      const double (&bias)[forecast_weights::members*M]) noexcept {
        std::array<double,M> output{};
        for (std::size_t j=0;j<M;++j) {
            const std::size_t k=model*M+j;
            double z=bias[k];
            for (std::size_t i=0;i<N;++i) z+=weight[k*N+i]*input[i];
            output[j]=M==1 ? sigmoid(z) : z*sigmoid(z);
        }
        return output;
    }

    float infer(int side,const Packet& x) const noexcept {
        using namespace forecast_weights;
        constexpr int width=36+6+12+8+8;
        static_assert(std::size(mean)==width);
        std::array<double,width> h{};
        int i=0;
        const auto add=[&](double v) {
            h[i]=std::clamp((v-mean[i])/scale[i],-5.,5.);
            ++i;
        };
        const double m=side ? -1. : 1.;
        const double sign[]{1,m,m,1,1,m};
        for(int leg:{side,1-side}) {
            const int b=6*leg;
            for(int j=0;j<6;++j) add(sign[j]*x[b+j]);
            for(int j=0;j<6;++j) add(sign[j]*x[12+b+j]);
            for(int j=0;j<6;++j) add(sign[j]*(double(x[24+b+j])-x[b+j]));
        }
        const double imu[]{m,1,m,1,m,1};
        for(int j=0;j<6;++j) add(imu[j]*x[36+j]);
        for(int lag:{4,10}) {
            const auto& old=history_[(head_+10-lag)%10];
            for(int j=0;j<6;++j) {
                const int k=side*6+j;
                add(sign[j]*(double(x[12+k])-old[k]));
            }
        }
        const bool valid=x[109]<x[110];
        add(x[42]); add(valid?x[109]:0.); add(valid?x[110]:0.);
        add(valid); add(x[111]); add(x[115]); add(x[113+side]); add(x[114-side]);
        for(double dt:{0.,.028}) {
            double toe=0.,heel=0.,forward=0.,low[2]{};
            for(int leg=0;leg<2;++leg) {
                const double age=dt+.001*x[111];
                const auto q=[&](int k){return x[k]+age*x[12+k];};
                const double hip=q(leg*6),knee=hip+q(leg*6+3),ankle=knee+q(leg*6+4);
                const double sin_a=std::sin(ankle),cos_a=std::cos(ankle);
                const double z=-.30*(std::cos(hip)+std::cos(knee))-.132*sin_a-.043*cos_a;
                const double back=z+.186*sin_a;
                low[leg]=std::min(z,back);
                if(leg==side) {
                    toe=z; heel=back;
                    forward=-.30*(std::sin(hip)+std::sin(knee))+.132*cos_a-.043*sin_a
                           -(valid?x[110]:0.)+dt*x[42];
                }
            }
            add(forward); add(toe); add(heel); add(low[side]-low[1-side]);
        }
        double sum=0.;
        for(int model=0;model<members;++model) {
            const auto a=layer<48>(model,h,w0,b0);
            const auto b=layer<24>(model,a,w1,b1);
            sum+=layer<1>(model,b,w2,b2)[0];
        }
        return static_cast<float>(sum/members);
    }
public:
    void reset() noexcept { *this=Forecast{}; }
    ForecastResult step(const Packet& x) noexcept {
        ForecastResult result;
        for(const float v:x) if(!std::isfinite(v)) { reset(); return result; }
        LegVelocity dq{};
        std::copy_n(x.begin()+12,12,dq.begin());
        if(!ready_) { history_.fill(dq); ready_=true; }
        if(cooldown_) --cooldown_;
        if(near_) --near_;
        if(x[109]<x[110] && x[109]<.40f && x[110]>-.34f) near_=120;
        const bool enabled=near_ && x[112]>.5f && x[41]<-.64f &&
                           x[42]>.34f && x[42]<1.18f;
        int candidate=-1;
        if(enabled) {
            result.scores={infer(0,x),infer(1,x)};
            const int foot=result.scores[1]>result.scores[0];
            const float p=result.scores[foot];
            if(p>=forecast_weights::threshold && p-result.scores[1-foot]>.08f) candidate=foot;
        }
        history_[head_]=dq;
        head_=(head_+1)%10;
        if(!cooldown_ && candidate>=0 && previous_==candidate) {
            result.hit=candidate;
            cooldown_=50;
        }
        previous_=candidate;
        return result;
    }
};
}  // namespace foresight
