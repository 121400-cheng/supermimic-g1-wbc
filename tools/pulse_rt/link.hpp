#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace pulse {
using Joint = std::array<float,12>;
namespace detail {
inline constexpr int axis[]{0,3,4};
inline constexpr double cap[]{4.,4.,3.};
// Historical calibration. First three entries reduce torque opposing the
// projected servo error. Next three cells are lookahead times in ms, then
// three phase gains, hold decay, catch-up step and late braking relief.
// [12..14] sender relief; [15..19] hold, fall and deadband; [20..22] return.
// [23..25] recovery when effort helps; [26] receiver rise threshold.
inline constexpr double tuning[]{
    .18,.25,.12, 12.,12.,10., .40,.45,.45, .70,.85,.08, .015,.08,.12,
    .30,.6,.30,.010,.080, .025,.03,.04, .25,.25,.25,.75};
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
            const double preview=std::min(tuning[14]*mag,tuning[12]*drop+tuning[13]*mag*release);
            const double wanted=std::copysign(mag-preview,f);
            const double tail=std::lerp(.00005*left*left*left,.30*left,.25);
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
    Joint position_{},speed_{},target_{};
    bool observed_{};
    double stall_{};
public:
    // Optional one-shot servo observation for the next installation only.
    // The offline planner deliberately does not receive a measurement.
    void observe(const std::array<float,29>& q,const std::array<float,29>& dq,
                 const std::array<float,29>& desired) noexcept {
        std::copy_n(q.begin(),12,position_.begin());
        std::copy_n(dq.begin(),12,speed_.begin());
        std::copy_n(desired.begin(),12,target_.begin());
        observed_=true;
    }
    void reset() noexcept { *this=Receiver{}; }
    void commit(const Joint& installed) noexcept { last_=installed; }
    Joint step(const Joint& bias,const Joint& sent,int side,int elapsed_ms,int rise_ms,
               int age_ms,bool new_packet,bool enabled) noexcept {
        using namespace detail;
        if(!enabled || age_ms<0 || age_ms>24 || !valid(bias,sent,side,elapsed_ms,rise_ms)){
            reset();return {};
        }
        const bool observed=observed_;
        observed_=false;
        std::array<double,3> miss{};
        if(observed)for(int i=0;i<3;i++){
            const int j=6*side+axis[i];
            if(!(std::abs(position_[j])<10 && std::abs(speed_[j])<100 &&
                 std::abs(target_[j])<10)){reset();return {};}
            miss[i]=double(target_[j])-position_[j]-.001*tuning[3+i]*speed_[j];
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
        const double gap=elapsed_ms-time_;
        const double late=unit((age_ms-12.)/6.);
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
            // Direction matters: a forward drive command can be a brake for
            // the actual joint even when its incremental target is increasing.
            const double v=velocity_[i];
            const double braking=unit(std::abs(v))*(f*v<0.);
            const double coast=unit((elapsed_ms-rise_ms-116.)/26.)*(f*bias[j]>0.);
            const double amount=unit((std::abs(miss[i])-tuning[18])/tuning[19]);
            const double behind=observed && miss[i]*f<0. ?amount:0.;
            const double helpful=observed && miss[i]*f>0. ?amount:0.;
            double relief=(tuning[6+i]+late*tuning[11])*braking
                      +tuning[17]*coast+returning*tuning[20+i];
            relief=relief*(1.-helpful*tuning[23+i])+tuning[i]*behind;
            // Continue a falling envelope during a hold, never restore the
            // entire stale packet when feedback approaches a sign reversal.
            const double cutoff=cap[i]*(1.-tuning[15]*risk);
            const double held=holds_ && falling_[i]>0.?
                std::max(0.,std::abs(last_[j])-tuning[9]*falling_[i]):cutoff;
            const double target=std::copysign(std::min({cutoff,held,mag*unit(1.-relief)}),f);
            const double step=std::abs(target-last_[j])>tuning[26]?tuning[10]:tuning[16];
            out[j]=age_ms?bounded(target,f,last_[j],step,cap[i]):sent[j];
        }
        time_=elapsed_ms; side_=side; rise_=rise_ms; age_=age_ms;
        q_=bias; ff_=sent; last_=out;
        return out;
    }
};
} // namespace pulse
