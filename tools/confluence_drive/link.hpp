#pragma once
#include "../bridge_drive/link.hpp"

namespace confluence {
using Sender = bridge::Sender;
using Joint = bridge::Joint;
namespace detail {
// Minimum assumed release per 2 ms, measured release multiplier,
// predicted skip fraction, margin left for a single installation.
// Separate gain for hips/ankles permits an ablation of knee-only braking.
inline constexpr double tuning[]{.15,1.25,.50,.94,.70};
}

// Predict the smallest same-sign authority available on the next receipt
// if the transport returns towards the fastest link seen in this action.
// Only reduce the original receiver output. Never manufacture permission.
class Receiver {
    bridge::Receiver base_{};
    int side_{-1},rise_{},phase_{},age_{},minimum_{};
    Joint sent_{},bias_{},last_{};
    std::array<double,3> slope_{};
    bool observed_{},variable_{};
    std::array<bool,2> bad_{};

public:
    void reset() noexcept { *this=Receiver{}; }
    void commit(const Joint& actual) noexcept {
        for(float v:actual)if(!std::isfinite(v)){reset();return;}
        last_=actual;
        base_.commit(actual);
    }
    void observe(const std::array<float,29>& q,const std::array<float,29>& dq,
                 const std::array<float,29>& desired) noexcept {
        base_.observe(q,dq,desired);
        observed_=true;
        bad_={};
        for(int s=0;s<2;++s)for(int idx:pulse::detail::axis){
            const auto j=6*s+idx;
            if(!(std::abs(q[j])<10 && std::abs(dq[j])<100 && std::abs(desired[j])<10))
                bad_[s]=true;
        }
    }
    Joint step(const Joint& bias,const Joint& sent,int side,int t,int rise,
               int age,bool fresh,bool enabled) noexcept {
        const bool same=side==side_ && rise==rise_;
        if(!enabled || age<0 || age>24 || !pulse::detail::valid(bias,sent,side,t,rise)
           || (observed_ && bad_[side])
           || (!fresh && (!same || t!=phase_ || age!=age_+2 || bias!=bias_ || sent!=sent_))
           || (fresh && same && (t<=phase_ || t+age!=phase_+age_+2))) {
            reset();return {};
        }
        if(!same){slope_={};last_={};variable_=false;minimum_=age;}
        variable_|=same && age!=age_;
        minimum_=std::min(minimum_,age);
        auto out=base_.step(bias,sent,side,t,rise,age,fresh,enabled);
        using detail::tuning;
        const double span=1.+.5*tuning[2]*(age-minimum_);
        for(int i=0;i<3;++i){
            const int j=side*6+pulse::detail::axis[i];
            const double mag=std::abs(double(sent[j]));
            if(fresh && same){
                const double rate=2.*(std::abs(double(sent_[j]))-mag)/(t-phase_);
                slope_[i]=sent_[j]*sent[j]>0.f?std::clamp(rate,0.,.60):0.;
            }
            if(!observed_ || !variable_ || age<=minimum_)continue;
            const double factor=i==1?1.:tuning[4];
            const double release=factor*std::min(.6,tuning[0]+tuning[1]*slope_[i]);
            const double projected=std::max(0.,mag-span*release);
            const double floor=std::max(0.,std::abs(double(last_[j]))-.60);
            const double request=std::min(std::abs(double(out[j])),std::max(floor,projected+tuning[3]));
            out[j]=float(std::copysign(request,out[j]));
        }
        phase_=t;side_=side;rise_=rise;age_=age;sent_=sent;bias_=bias;
        observed_=false;
        commit(out);
        return out;
    }
};
} // namespace confluence
