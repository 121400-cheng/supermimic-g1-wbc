#pragma once
#include "../foresight_rt/anticipate.hpp"
#include "swing.hpp"
#include "horizon.hpp"
#include "inverse.hpp"

namespace arc {
struct Effect : foresight::Effect {
    HorizonResult steady{},adaptive{};
    Motion plan{};
    float ff{}, request{}, rate{}, accel{};
    int applied_hit{-1}, trimmed{};
};

// Reduce both increments together when the current or extrapolated local PD
// request has little room. A reduction that relieves saturation is admissible.
inline float room(float nominal,float add,float limit) noexcept {
    if (add==0.f) return 1.f;
    const float cap=std::max(.90f*limit,std::abs(nominal));
    return std::clamp((std::copysign(cap,add)-nominal)/add,0.f,1.f);
}

class Control {
    foresight::Control prior_;
    Horizon fixed_,adaptive_;
    Swing swing_;
    Inverse inverse_;
    const bool old_, cue_, powered_, fixed_mode_;
    static std::string name(const std::string& s) {return s.substr(0,s.find('@'));}
    static bool old(const std::string& s) {return s=="relay" || s=="predict" || s=="combined";}
    static std::string prior(const std::string& s) {
        if (s.find('@')==std::string::npos) throw std::invalid_argument("Missing timing");
        return old(name(s)) ? s : "relay"+s.substr(s.find('@'));
    }
public:
    explicit Control(const std::string& s) : prior_(prior(s)), old_(old(name(s))),cue_(name(s)=="cue"),
        powered_(name(s)=="powered" || name(s)=="arc"),
        fixed_mode_(name(s)=="fixed" || name(s)=="powered") {
        if (!old_ && !cue_ && !powered_ && !fixed_mode_ && name(s)!="swing")
            throw std::invalid_argument("Unknown Arc arm");
    }
    void reset() noexcept {
        prior_.reset(); fixed_.reset(); adaptive_.reset(); swing_.reset(); inverse_.reset();
    }
    Effect step(const supermimic::G1LowState& s, supermimic::G1LowCmd& out,
                const supermimic::G1RealtimeController::Config& cfg, const std::array<float,999>& packet,
                uint64_t tick, uint64_t source, bool authorized) {
        const auto ref=out.q_des;
        Effect e;
        static_cast<foresight::Effect&>(e)=prior_.step(s,out,cfg,packet,tick,source,authorized);
        const auto x=foresight::signals(s,ref,packet,tick*2000,source,
                               authorized && out.policy_seq && !out.estop_active,e.score);
        e.steady=fixed_.step(x,e.actuator,false);
        e.adaptive=adaptive_.step(x,e.actuator,true);
        if(old_) return e;
        const auto& f=fixed_mode_?e.steady:e.adaptive;
        const bool allowed=e.enabled && e.near;
        e.applied_hit=f.hit;
        e.plan=swing_.step(x,f.hit,f.eta_ms,e.actuator,allowed);
        auto& m=e.plan;
        if(cue_ && m.stage) {
            // Same timing, contact permission and refusal checks, but keep
            // the previous stage's small fixed joint amplitudes.
            const double time=m.millis*.001,rise=m.rise_ms*.001;
            const double z=m.stage==1?fifth(time,rise).p:
                m.stage==2?1.:1.-fifth(time-rise-.012,.088).p;
            m.q.fill(0);m.dq.fill(0);m.ddq.fill(0);
            m.q[m.side*6]=-.0018*z;m.q[m.side*6+3]=.006*z;m.q[m.side*6+4]=-.0036*z;
            m.achievable_mm=0;
        }
        const auto tau=inverse_.step(x,cfg,e.actuator,m.q,m.dq,m.ddq,allowed && powered_ && m.stage);
        for(int j=0;j<12;++j){
            if(!(std::abs(m.q[j])<=.040001f && std::abs(m.dq[j])<=1.71f && std::abs(m.ddq[j])<=120.f &&
                 std::abs(tau[j])<=std::min(.06f*cfg.torque_limit[j],4.f)+1e-5f))
                throw std::runtime_error("Trajectory contract");
            if(m.q[j]==0 && tau[j]==0)continue;
            if(!allowed || j/6!=m.side || !(out.kp[j]>0.f && cfg.torque_limit[j]>0.f))
                throw std::runtime_error("Outside swing authority");
            const float nominal=out.kp[j]*(ref[j]-s.q[j])-out.kd[j]*s.dq[j];
            const float delta=out.kp[j]*m.q[j]+tau[j];
            const float future=nominal-.001f*(x[111]+e.actuator)*out.kp[j]*s.dq[j];
            float a=std::min(room(nominal,delta,cfg.torque_limit[j]),room(future,delta,cfg.torque_limit[j]));
            // Check the latest policy target as well as the state at planning.
            constexpr float low[]{-2.5307f,0,0,-.087267f,-.87267f,0};
            constexpr float high[]{2.8798f,0,0,2.8798f,.5236f,0};
            if(m.q[j]!=0) {
                const float left=m.q[j]>0 ? high[j%6]-.005f-ref[j] : ref[j]-low[j%6]-.005f;
                a=std::min(a,std::clamp(left/std::abs(m.q[j]),0.f,1.f));
            }
            e.trimmed+=a<.99999f;
            e.request=std::max(e.request,std::abs(m.q[j]));
            e.rate=std::max(e.rate,std::abs(m.dq[j]));
            e.accel=std::max(e.accel,std::abs(m.ddq[j]));
            e.bias=std::max(e.bias,std::abs(a*m.q[j]));
            e.ff=std::max(e.ff,std::abs(a*tau[j]));
            out.q_des[j]=ref[j]+a*m.q[j];
            out.tau_ff[j]=a*tau[j];
            out.tau_total[j]=std::clamp(nominal+a*delta,-cfg.torque_limit[j],cfg.torque_limit[j]);
        }
        return e;
    }
};
} // namespace arc
