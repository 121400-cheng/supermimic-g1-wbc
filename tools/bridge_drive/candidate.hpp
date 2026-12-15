#pragma once
#include "../pulse_rt/link.hpp"

namespace bridge {
using Sender = pulse::Sender;
using Joint = pulse::Joint;
namespace detail {
// [0] decay, [1] hold envelope, [2..4] help, [5..7] unload,
// [8] prediction ms, [9] ramp width in radians, [10] shrink at reversal.
// [11] restore knee braking around first transfer to avoid excessive lag.
inline constexpr double gain[]{.99,0.,1.,0.,1.,0.,0.,.10,8.,.005,.05,1.};
}

// Start from Pulse's bounded command. A gap in the received phase or a
// confirmed hold enables a transient correction. Constant latency alone is
// insufficient. Only observations available at installation enter this path.
class Receiver {
    pulse::Receiver base_{};
    int side_{-1},rise_{},time_{},age_{},holds_{};
    double risk_{};
    Joint sent_{},bias_{},last_{},error_{},speed_{};
    bool observed_{};
public:
    void observe(const std::array<float,29>& q,const std::array<float,29>& dq,
                 const std::array<float,29>& desired) noexcept {
        base_.observe(q,dq,desired);
        for(int j=0;j<12;++j) {
            error_[j]=desired[j]-q[j];
            speed_[j]=dq[j];
            if(!(std::abs(q[j])<10 && std::abs(dq[j])<100 && std::abs(desired[j])<10))
                speed_[j]=100.f;
        }
        observed_=true;
    }
    void reset() noexcept { *this=Receiver{}; }
    void commit(const Joint& installed) noexcept { last_=installed; base_.commit(installed); }
    Joint step(const Joint& bias,const Joint& sent,int side,int t,int rise,
               int age,bool fresh,bool enabled) noexcept {
        using pulse::detail::axis;
        using pulse::detail::unit;
        using detail::gain;
        const bool same=side==side_ && rise==rise_;
        if(!enabled || age<0 || age>24 || !pulse::detail::valid(bias,sent,side,t,rise)
           || (!fresh && (!same || t!=time_ || age!=age_+2 || bias!=bias_ || sent!=sent_))
           || (fresh && same && (t<=time_ || t+age!=time_+age_+2))) {
            reset();return {};
        }
        if(observed_)for(int i=0;i<3;++i)if(!(std::abs(speed_[6*side+axis[i]])<100)) {
            reset();return {};
        }
        if(!same){risk_=0.;last_={};}
        holds_=fresh?0:holds_+1;
        risk_=!fresh || (same && t-time_>2)?1.:risk_*gain[0];
        if(risk_<.005)risk_=0.;
        Joint out=base_.step(bias,sent,side,t,rise,age,fresh,enabled);
        if(observed_ && risk_>0. && age>0 && gain[9]>0.)for(int i=0;i<3;++i) {
            const int j=side*6+axis[i];
            const double f=sent[j], mag=std::abs(f);
            const double projected=error_[j]-.001*gain[8]*speed_[j];
            const double level=unit(std::abs(projected)/gain[9])*risk_;
            double request=std::abs(out[j]);
            if(projected*f>0.) request+=level*gain[2+i]*(mag-request);
            if(projected*f<0.) request*=1.-level*gain[5+i];
            if(i==1 && f<0.) {
                const double window=unit((t-.40*rise)/12.)*unit((rise+24.-t)/12.);
                request+=gain[11]*window*risk_*(mag-request);
            }
            if(holds_) {
                const double take=gain[1]*unit(holds_/3.);
                const double brake=unit(std::abs(speed_[j]))*(speed_[j]*f<0.);
                request*=(1.-take)*(1.-gain[10]*brake);
            }
            const double value=std::copysign(request,f);
            out[j]=pulse::detail::bounded(value,f,last_[j],.95,pulse::detail::cap[i]);
        }
        observed_=false;
        side_=side;rise_=rise;time_=t;age_=age;bias_=bias;sent_=sent;
        commit(out);
        return out;
    }
};
} // namespace bridge
