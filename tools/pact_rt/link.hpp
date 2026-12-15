#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace pact {
using Joint = std::array<float,12>;
namespace detail {
inline constexpr int axis[]{0,3,4};
inline constexpr double cap[]{4.,4.,3.};
// Coordinate search on historical Strata local fixtures only.
// [0..2] forecast horizon, deceleration weight and maximum attenuation.
// [3..5] catch-up slew, retained descent and hold-induced exposure.
// [6..14] joint and phase terms, [15] catch-up threshold.
// [16..20] old packet compensation and release slope. [21..26]
// speed-related phase terms remain at zero after calibration.
inline constexpr double tuning[]{
    .015,.30,.25, .95,.55,.70, 0.,0.,.05, .60,.80,1., .05,0.,.05,.75,
    0.,0.,.015,.25,.1, 0.,0.,0.,0.,0.,0.};
inline bool valid(const Joint& bias,const Joint& raw,int side,int t,int rise) noexcept {
    if ((side!=0 && side!=1) || t<0 || rise<50 || rise>88 || t>=rise+172)return false;
    bool any=false;
    for(int i=0;i<3;++i){
        const int j=6*side+axis[i];
        if(!(std::abs(bias[j])<=.055001f && std::abs(raw[j])<=cap[i]+1.e-5))return false;
        any |= raw[j]!=0.f;
    }
    return any;
}
inline double unit(double x) noexcept { return std::clamp(x,0.,1.); }
// Project into the signed interval authorised by this packet. Reduced
// authority and loss of permission take priority over growth limits.
inline float bounded(double request,double raw,double previous,double step,double limit) noexcept {
    const double slew=std::clamp(request,previous-step,previous+step);
    return float(std::copysign(std::clamp(std::copysign(1.,raw)*slew,0.,std::min(limit,std::abs(raw))),raw));
}
} // namespace detail

// Delayed links only. The sender has no receipt clock or hidden plant state.
class Sender {
    Joint last_{},ff_{},q_{};
    int side_{-1},time_{},rise_{};
public:
    void reset() noexcept { *this=Sender{}; }
    void commit(const Joint& sent) noexcept { last_=sent; }
    Joint step(const Joint& bias,const Joint& raw,int side,int elapsed_ms,
               int rise_ms,bool active) noexcept {
        using namespace detail;
        if(!active || !valid(bias,raw,side,elapsed_ms,rise_ms)){reset();return {};}
        if(side!=side_ || rise_ms!=rise_)reset();
        if(side_>=0 && elapsed_ms!=time_+2){reset();return {};}
        const double left=std::max(0.,rise_ms+170.-elapsed_ms);
        Joint out{};
        for(int i=0;i<3;++i){
            const int j=side*6+axis[i];
            const double f=raw[j],mag=std::abs(f);
            const double speed=side_<0?0.:500.*(bias[j]-q_[j]);
            // A decline in absolute torque predicts the approaching reversal.
            // Limit the loss to a fraction of the actually authorised torque.
            const double drop=std::clamp(std::abs(ff_[j])-mag,0.,.6);
            const double slowing=unit((elapsed_ms-.45*rise_ms)/12.)*unit((rise_ms+8.-elapsed_ms)/12.);
            const double release=slowing*unit(std::abs(speed))*(speed*f<0.);
            const double preview=std::min(tuning[2]*mag,tuning[0]*drop+tuning[1]*mag*release);
            const double wanted=std::copysign(mag-preview,f);
            const double tail=std::lerp(.00005*left*left*left,.30*left,tuning[20]);
            out[j]=bounded(wanted,f,last_[j],.6,std::min(cap[i],tail));
        }
        time_=elapsed_ms; side_=side; rise_=rise_ms;
        q_=bias; ff_=raw; last_=out;
        return out;
    }
};

// Run every 2 ms, including held packets. Clock checks use only received fields.
class Receiver {
    Joint last_{},ff_{},q_{};
    std::array<double,3> falling_{},velocity_{};
    int side_{-1},time_{},rise_{},age_{},holds_{};
    double stall_{};
public:
    void reset() noexcept { *this=Receiver{}; }
    void commit(const Joint& installed) noexcept { last_=installed; }
    Joint step(const Joint& bias,const Joint& sent,int side,int elapsed_ms,int rise_ms,
               int age_ms,bool new_packet,bool enabled) noexcept {
        using namespace detail;
        if(!enabled || age_ms<0 || age_ms>24 || !valid(bias,sent,side,elapsed_ms,rise_ms)){
            reset();return {};
        }
        if(new_packet && (side!=side_ || rise_ms!=rise_))reset();
        if((!new_packet && (side!=side_ || rise_ms!=rise_ || elapsed_ms!=time_ ||
             age_ms!=age_+2 || q_!=bias || ff_!=sent)) ||
           (new_packet && side_>=0 && (elapsed_ms<=time_ || elapsed_ms+age_ms!=time_+age_+2))){
            reset();return {};
        }
        holds_=new_packet?0:holds_+1;
        stall_=new_packet?stall_*.88:std::max(stall_,double(holds_));
        const double risk=unit((stall_-1.)/3.)*unit((age_ms-8.)/8.);
        const double crest=std::min(std::abs(elapsed_ms-rise_ms),
                                    std::abs(elapsed_ms-rise_ms-48));
        const double exposure=unit((age_ms+12.-crest)/12.);
        const double gap=elapsed_ms-time_;
        const double late=unit((age_ms-12.)/6.);
        const double weight=unit(age_ms/8.)*(1.-late*tuning[11]);
        const double returning=unit((elapsed_ms-rise_ms-32.)/32.);
        Joint out{};
        for(int i=0;i<3;++i){
            const int j=side*6+axis[i];
            const double f=sent[j],mag=std::abs(f);
            if(new_packet && gap>0){
                const double v=1000.*(bias[j]-q_[j])/gap;
                velocity_[i]+=unit(.25*gap)*(std::clamp(v,-2.1,2.1)-velocity_[i]);
                falling_[i]=std::clamp(2.*(std::abs(ff_[j])-mag)/gap,0.,.6);
            }
            const double speed=unit(std::abs(velocity_[i]));
            const double brake=speed*(velocity_[i]*f<0.);
            const double coast=unit((elapsed_ms-rise_ms-116.)/26.)*(f*bias[j]>0.);
            const double attenuation=std::lerp(tuning[12+i],tuning[6+i],returning);
            const double slow=late*(tuning[16+i]*returning+tuning[19]*brake);
            const double impulse=returning*speed*(f*velocity_[i]>0.)*tuning[21+i];
            const double approach=late*(1.-returning)*speed*(f*velocity_[i]>0.)*tuning[24+i];
            const double gain=unit(1.-weight*(attenuation+tuning[9]*brake+tuning[10]*coast)-slow-impulse-approach);
            // During a hold, continue the measured downward trend. Once
            // repeated, reduce even a saturated plateau to soften a skip.
            const double missed=tuning[4]*falling_[i];
            const double cutoff=cap[i]*(1.-tuning[5]*risk*exposure);
            const double held=holds_ && missed>0.?std::max(0.,std::abs(last_[j])-missed):cutoff;
            const double target=std::copysign(std::min({cutoff,held,mag*gain}),f);
            // Reserve faster catch-up for a substantial gap, not ordinary
            // small tracking errors or a slightly steeper gain schedule.
            const double step=std::abs(target-last_[j])>tuning[15]?tuning[3]:.6;
            out[j]=age_ms?bounded(target,f,last_[j],step,cap[i]):sent[j];
        }
        time_=elapsed_ms; side_=side; rise_=rise_ms; age_=age_ms;
        q_=bias; ff_=sent; last_=out;
        return out;
    }
};
} // namespace pact
