#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace accord {
using Joint = std::array<float,12>;
namespace detail {
inline constexpr int axis[]{0,3,4};
inline constexpr double cap[]{4.,4.,3.};
// Fitted on historical Pact trajectories; separate production namespace.
// [0..2] observer position feedback, [3..5] prediction horizon in ms,
// [6..11] drive and braking relief, [12..14] return-phase relief,
// [15..19] holds, late arrival and motor model, [20..23] sender,
// [24..26] velocity lead for each axis in ms.
inline constexpr double tuning[]{
    0.,0.,18., 7.,9.,28., 0.,0.,.02, .95,.95,.95, 0.,.015,.10,
    0.,0.,.20,1.31,.50, 0.,.20,.25,.20, 0.,0.,25.};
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
            const double preview=std::min(tuning[22]*mag,tuning[20]*drop+tuning[21]*mag*release);
            const double wanted=std::copysign(mag-preview,f);
            const double tail=std::lerp(.00005*left*left*left,.30*left,tuning[23]);
            out[j]=bounded(wanted,f,last_[j],.6,std::min(cap[i],tail));
        }
        time_=elapsed_ms; side_=side; rise_=rise_ms;
        q_=bias; ff_=raw; last_=out;
        return out;
    }
};

// Open-loop estimate of the incremental mechanical response. Inputs are
// the PREVIOUS installed bias and final effort including any local veto.
// Inverse constrained inertia and gravity gradient linearised at knee .7 rad
// in arc_rt/inverse_model.hpp. Model states are never sensor measurements.
class Estimate {
    using V=std::array<double,3>;
    V motor_{};
public:
    V p{}, v{};
    void advance(const Joint& bias,const Joint& tau,int side) noexcept {
        constexpr double inv[3][3]={{17.904294,-5.699841,-1.240630},
            {-5.699841,15.723724,-4.038071},{-1.240630,-4.038071,104.01306}};
        constexpr double grav[3][3]={{18.925122,4.213764,.198365},
            {4.213764,4.213764,.198365},{.198365,.198365,.198365}};
        constexpr double kp[]{40.179239,99.098428,28.501246};
        constexpr double kd[]{2.557890,6.308802,1.814446};
        V rhs{};
        for(int i=0;i<3;++i){
            const int j=side*6+detail::axis[i];
            const double u=kp[i]*(bias[j]-p[i])-kd[i]*v[i]+tau[j];
            motor_[i]+=.36*(u-motor_[i]);
            rhs[i]=motor_[i]-detail::tuning[19]*v[i];
            for(int a=0;a<3;++a)rhs[i]-=grav[i][a]*p[a];
        }
        for(int i=0;i<3;++i){
            for(int a=0;a<3;++a)v[i]+=.002*inv[i][a]*rhs[a]/detail::tuning[18];
            p[i]+=.002*v[i];
        }
    }
};

// Run every 2 ms, including held packets. Clock checks use only received fields.
class Receiver {
    Joint last_{},ff_{},q_{};
    std::array<double,3> falling_{},velocity_{};
    int side_{-1},time_{},rise_{},age_{},holds_{};
    Estimate state_{};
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
        if(side_>=0)state_.advance(q_,last_,side_);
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
            // Project short-horizon position error on the signed torque.
            // A lag gives back part of the relief. An overshoot unloads.
            const double v=velocity_[i]*unit(1.-.23*holds_);
            const double miss=bias[j]-state_.p[i]+.001*(tuning[3+i]*(v-state_.v[i])+tuning[24+i]*v);
            const double drive=unit(std::abs(v))*(f*v>=0?tuning[6+i]:tuning[9+i]);
            const double relief=drive+returning*tuning[12+i]+late*tuning[17]*(f*v<0.);
            const double ratio=unit(1.-relief);
            const double requested=mag*ratio+tuning[i]*miss*std::copysign(1.,f);
            const double cutoff=cap[i]*(1.-tuning[16]*risk);
            const double held=holds_ && falling_[i]>0.?
                std::max(0.,std::abs(last_[j])-tuning[15]*falling_[i]):cutoff;
            const double allowed=std::min({mag,cutoff,held});
            const double target=std::copysign(std::clamp(requested,0.,allowed),f);
            const double step=std::abs(target-last_[j])>.75?.95:.60;
            out[j]=age_ms?bounded(target,f,last_[j],step,cap[i]):sent[j];
        }
        time_=elapsed_ms; side_=side; rise_=rise_ms; age_=age_ms;
        q_=bias; ff_=sent; last_=out;
        return out;
    }
};
} // namespace accord
