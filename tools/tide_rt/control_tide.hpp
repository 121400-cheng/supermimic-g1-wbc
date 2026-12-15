#pragma once
#include "../span_rt/control_span.hpp"
#include "sweep.hpp"
#include "heave.hpp"
#include "drive.hpp"

namespace tide {
struct Effect : span::Effect, Trace {};

class Control {
    span::Control base_;
    Vertical z_;
    heave::Planner scalar_;
    Planner planner_;
    span::Drive prev_;
    Drive drive_;
    const std::string mode_;
    static std::string name(const std::string& s) {return s.substr(0,s.find('@'));}
    static bool old(const std::string& s){return name(s)=="relay" || name(s)=="span";}
public:
    explicit Control(const std::string& s):
        base_(old(s)?s:"relay"+s.substr(s.find('@'))), mode_(name(s)){
        if(!old(s) && mode_!="heave" && mode_!="sweep" && mode_!="flow"
                && mode_!="guard" && mode_!="tide")throw std::invalid_argument("Unknown Tide arm");
    }
    void reset() noexcept {
        base_.reset(); z_.reset(); scalar_.reset(); planner_.reset(); prev_.reset(); drive_.reset();
    }
    Effect step(const supermimic::G1LowState& s, supermimic::G1LowCmd& out,
                const supermimic::G1RealtimeController::Config& cfg, const std::array<float,999>& packet,
                uint64_t tick, uint64_t source, bool authorized) {
        const auto ref=out.q_des;
        Effect e;
        static_cast<span::Effect&>(e)=base_.step(s,out,cfg,packet,tick,source,authorized);
        const auto x=foresight::signals(s,ref,packet,tick*2000,source,
                              authorized && out.policy_seq && !out.estop_active,e.score);
        z_.update(x);
        if(e.adaptive.hit>=0){
            const double t=.001*e.adaptive.eta_ms;
            e.dz=1000.*z_.predict(t);
            e.old_dz=1000.*span::future::predict(x,t)[12];
        }
        if(old(mode_))return e;
        const bool allowed=e.enabled && e.near;
        e.applied_hit=e.adaptive.hit;
        if(mode_=="heave"){
            heave::Info h;
            e.plan=scalar_.step(x,e.applied_hit,e.adaptive.eta_ms,e.actuator,allowed,tick%10==0,true,h,z_);
            e.lip={h.edge_x,h.edge_age,h.section,h.shortfall,h.expected,h.station,h.deck,h.locked,h.epoch};
        }else{
            e.plan=planner_.step(x,e.applied_hit,e.adaptive.eta_ms,e.actuator,allowed,tick%10==0,
                                 e.lip,e,z_,mode_!="sweep",mode_=="guard" || mode_=="tide");
        }
        const auto& m=e.plan;
        const bool permit=allowed && m.stage;
        const auto tau=mode_=="tide"?drive_.step(x,cfg,e.actuator,m.q,m.dq,m.ddq,permit):
                                    prev_.step(x,cfg,e.actuator,m.q,m.dq,m.ddq,permit);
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
} // namespace tide

