#pragma once
#include "horizon_weights.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace arc {
struct HorizonResult {
    std::array<float,2> scores{};
    int hit{-1};
    float eta_ms{}, window_ms{80.f};
};

// 500 Hz, current command and delayed proprioception only. The target is
// NEW wall contact 40..120 ms after sending, not the current contact state.
class Horizon {
    using Packet = std::array<float,116>;
    using LegVelocity = std::array<float,12>;
    std::array<LegVelocity,40> history_{};
    int head_{}, near_{}, previous_{-1}, cooldown_{};
    int phase_{};
    bool ready_{};

    static double sigmoid(double z) noexcept {
        return 1./(1.+std::exp(-std::clamp(z,-60.,60.)));
    }
    template <std::size_t M, std::size_t N>
    static auto layer(int model, const std::array<double,N>& input,
                      const double (&weight)[horizon_weights::members*M*N],
                      const double (&bias)[horizon_weights::members*M]) noexcept {
        std::array<double,M> output{};
        for (std::size_t j=0;j<M;++j) {
            const std::size_t k=model*M+j;
            double z=bias[k];
            for (std::size_t i=0;i<N;++i) z+=weight[k*N+i]*input[i];
            output[j]=M==5 ? z : z*sigmoid(z);
        }
        return output;
    }

    std::array<double,4> infer(int side,const Packet& x) const noexcept {
        using namespace horizon_weights;
        constexpr int width=36+6+12+8+16+12;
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
            const auto& old=history_[(head_+40-lag)%40];
            for(int j=0;j<6;++j) {
                const int k=side*6+j;
                add(sign[j]*(double(x[12+k])-old[k]));
            }
        }
        const bool valid=x[109]<x[110];
        add(x[42]); add(valid?x[109]:0.); add(valid?x[110]:0.);
        add(valid); add(x[111]); add(x[115]); add(x[113+side]); add(x[114-side]);
        for(double dt:{0.,.028,.068,.110}) {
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
        for(int lag:{20,40}) {
            const auto& old=history_[(head_+40-lag)%40];
            for(int j=0;j<6;++j) {
                const int k=side*6+j;
                add(sign[j]*(double(x[12+k])-old[k]));
            }
        }
        std::array<double,4> mass{};
        for(int model=0;model<members;++model) {
            const auto a=layer<64>(model,h,w0,b0);
            const auto b=layer<32>(model,a,w1,b1);
            auto z=layer<5>(model,b,w2,b2);
            const double peak=*std::max_element(z.begin(),z.end());
            double sum=0.;
            for(double& v:z) { v=std::exp(v-peak); sum+=v; }
            for(int j=0;j<4;++j) mass[j]+=z[j+1]/sum;
        }
        for(double& v:mass) v/=members;
        return mass;
    }

    static float center(const Packet& x,float actuator_ms) noexcept {
        const double velocity=std::max({std::abs(x[12]),std::abs(x[15]),std::abs(x[18]),std::abs(x[21])});
        const double tilt=(std::abs(double(x[36]))+std::abs(double(x[37])))*.35+
                          2.5*(std::abs(double(x[39]))+std::abs(double(x[40])));
        return static_cast<float>(std::clamp(52.+.75*std::clamp(double(x[111]),0.,20.)+
            actuator_ms+16.*std::min(velocity/8.,1.)+10.*std::min(tilt,1.),52.,108.));
    }
public:
    void reset() noexcept { *this=Horizon{}; }
    HorizonResult step(const Packet& x,float actuator_ms,bool adaptive) noexcept {
        HorizonResult result;
        if(!(actuator_ms>=0.f && actuator_ms<=20.f)) { reset(); return result; }
        for(const float v:x) if(!std::isfinite(v)) { reset(); return result; }
        if(adaptive) result.window_ms=center(x,actuator_ms);
        LegVelocity dq{};
        std::copy_n(x.begin()+12,12,dq.begin());
        if(!ready_) { history_.fill(dq); ready_=true; }
        if(cooldown_) --cooldown_;
        if(near_) --near_;
        if(phase_==0 && x[109]<x[110] && x[109]<.40f && x[110]>-.34f) near_=120;
        phase_=(phase_+1)%10;
        const bool enabled=near_ && x[112]==1.f && x[41]<-.64f && x[42]>.34f && x[42]<1.18f &&
                           x[111]>=0.f && x[111]<=20.f && x[115]>=0.f && x[115]+actuator_ms<60.f;
        int candidate=-1;
        std::array<float,2> eta{};
        if(enabled) {
            constexpr double bins[]{49.,69.,89.,110.};
            for(int foot=0;foot<2;++foot) {
                const auto mass=infer(foot,x);
                double score=0.,numerator=0.;
                for(int k=0;k<4;++k) {
                    const double distance=std::abs(bins[k]-result.window_ms);
                    const double w=mass[k]*(1.-.6*std::min(distance/50.,1.));
                    score+=w;
                    numerator+=bins[k]*w;
                }
                result.scores[foot]=static_cast<float>(score);
                eta[foot]=static_cast<float>(numerator/std::max(score,1.e-30));
            }
            const int side=result.scores[1]>result.scores[0];
            const float p=result.scores[side];
            if(p>=horizon_weights::threshold && p-result.scores[1-side]>.08f) candidate=side;
        }
        history_[head_]=dq;
        head_=(head_+1)%40;
        if(!cooldown_ && candidate>=0 && previous_==candidate) {
            result.hit=candidate;
            result.eta_ms=eta[candidate];
            cooldown_=50;
        }
        previous_=candidate;
        return result;
    }
};
}  // namespace arc
