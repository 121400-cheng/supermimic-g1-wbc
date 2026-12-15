#pragma once
#include "../arc_rt/control_arc.hpp"
#include "planner.hpp"
#include "drive.hpp"

namespace span {
struct Effect : arc::Effect { Info lip{}; };

class Control {
    arc::Control base_;
    Planner planner_;
    arc::Inverse inverse_;
    Drive drive_;
    const bool legacy_, lock_, passive_, enhanced_;
    static std::string name(const std::string& s) {return s.substr(0,s.find('@'));}
    static bool old(const std::string& s) {return name(s)=="relay" || name(s)=="arc";}
public:
    explicit Control(const std::string& s) :
        base_(old(s)?s:"relay"+s.substr(s.find('@'))),
        legacy_(old(s)),lock_(name(s)!="free"),passive_(name(s)=="passive"),enhanced_(name(s)=="span"){
        if(!legacy_ && !passive_ && !enhanced_ && lock_ && name(s)!="lock")
            throw std::invalid_argument("Unknown Span mode");
    }
    void reset() noexcept {base_.reset();planner_.reset();inverse_.reset();drive_.reset();}
    Effect step(const supermimic::G1LowState& s, supermimic::G1LowCmd& out,
                const supermimic::G1RealtimeController::Config& cfg, const std::array<float,999>& packet,
                uint64_t tick, uint64_t source, bool authorized) {
        const auto ref=out.q_des;
        Effect e;
        static_cast<arc::Effect&>(e)=base_.step(s,out,cfg,packet,tick,source,authorized);
        if(legacy_)return e;
        const auto x=foresight::signals(s,ref,packet,tick*2000,source,
                               authorized && out.policy_seq && !out.estop_active,e.score);
        const bool allowed=e.enabled && e.near;
        e.applied_hit=e.adaptive.hit;
        e.plan=planner_.step(x,e.applied_hit,e.adaptive.eta_ms,e.actuator,allowed,tick%10==0,lock_,e.lip);
        const auto& m=e.plan;
        const bool permit=allowed && !passive_ && m.stage;
        const auto tau=enhanced_?drive_.step(x,cfg,e.actuator,m.q,m.dq,m.ddq,permit):
                                  inverse_.step(x,cfg,e.actuator,m.q,m.dq,m.ddq,permit);
        for(int j=0;j<12;++j){
            if(!(std::abs(m.q[j])<=.055001f && std::abs(m.dq[j])<=2.063f && std::abs(m.ddq[j])<=127.1f &&
                 std::abs(tau[j])<=std::min(.06f*cfg.torque_limit[j],4.f)+1e-5f))
                throw std::runtime_error("Trajectory contract");
            if(m.q[j]==0 && tau[j]==0)continue;
            if(!allowed || j/6!=m.side || !(out.kp[j]>0.f && cfg.torque_limit[j]>0.f))
                throw std::runtime_error("Outside swing authority");
            const float nominal=out.kp[j]*(ref[j]-s.q[j])-out.kd[j]*s.dq[j];
            const float delta=out.kp[j]*m.q[j]+tau[j];
            const float future=nominal-.001f*(x[111]+e.actuator)*out.kp[j]*s.dq[j];
            float a=std::min(arc::room(nominal,delta,cfg.torque_limit[j]),arc::room(future,delta,cfg.torque_limit[j]));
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
} // namespace span

