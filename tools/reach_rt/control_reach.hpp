#pragma once
#include "control_tide.hpp"
#include "early.hpp"
#include "planner.hpp"

namespace reach {
struct Effect : span::Effect, Trace {
    arc::HorizonResult early{};
};

// Complement the swinging leg with a small extension of an estimated planted
// leg. Hip and ankle counter the knee increment to preserve pitch. The waist
// counter-rotates against the tilt and velocity seen at the planning instant.
class Support {
    double extend_{},roll_{},pitch_{};
public:
    void reset() noexcept {*this=Support{};}
    template<class State,class Command,class Config>
    void apply(const State& s,Command& out,const Config& cfg,const Packet& x,Effect& e) {
        const auto& m=e.plan;
        if(!m.stage){reset();return;}
        const int b=(1-m.side)*6;
        if(m.millis==0){
            reset();
            std::array<double,6> q{},other{};
            for(int j=0;j<6;j++){q[j]=x[b+j];other[j]=x[6*m.side+j];}
            const Vec up{-x[39],-x[40],-x[41]};
            const auto stance=arc::geometry(q,1-m.side,up);
            const auto action=arc::geometry(other,m.side,up);
            const double sep=action.sole-stance.sole;
            const double below=stance.sole-e.lip.deck;
            // Never use a simulator force or a future ground truth signal.
            if(sep<.002 || std::abs(below)>.050 || q[3]<.19 || q[3]>1.55)return;
            const double authority=std::clamp((sep+.004)/.030,.2,1.)*
                                    std::clamp(m.requested_mm/12.,.25,1.);
            extend_=std::min(.030,.04*q[3])*authority;
            roll_=authority*std::clamp(.19*x[40]-.015*x[36],-.016,.016);
            pitch_=authority*std::clamp(-.19*x[39]-.015*x[37]-.20*extend_,-.016,.016);
        }
        if(extend_<=0)return;
        const auto f=basis(.001*m.millis,.001*m.rise_ms);
        const double gain=f[0].p+.72*f[1].p;
        const auto apply_one=[&](int k,double requested,float low,float high){
            if(!(out.kp[k]>0 && cfg.torque_limit[k]>0 && std::isfinite(s.q[k]) &&
                 std::isfinite(s.dq[k]) && std::isfinite(out.q_des[k])))return 0.f;
            const float nominal=out.kp[k]*(out.q_des[k]-s.q[k])-out.kd[k]*s.dq[k];
            const float future=nominal-.001f*(x[111]+e.actuator)*out.kp[k]*s.dq[k];
            const float bound=cfg.torque_limit[k];
            float d=static_cast<float>(requested*gain);
            const auto gap=d>0 ? high-.010f-std::max(s.q[k],out.q_des[k])
                               : std::min(s.q[k],out.q_des[k])-low-.010f;
            d=std::copysign(std::min(std::abs(d),std::max(0.f,gap)),d);
            if(!d)return 0.f;
            const float delta=out.kp[k]*d;
            const float scale=std::min(arc::room(nominal,delta,bound),arc::room(future,delta,bound));
            d*=scale;
            out.q_des[k]+=d;
            out.tau_total[k]=std::clamp(nominal+out.kp[k]*d,-bound,bound);
            e.bias=std::max(e.bias,std::abs(d));
            return std::abs(d);
        };
        e.stance=std::max({apply_one(b,.5*extend_,-2.5307f,2.8798f),
                        apply_one(b+3,-extend_,-.087267f,2.8798f),
                        apply_one(b+4,.5*extend_,-.87267f,.5236f)});
        e.waist=std::max(apply_one(13,roll_,-.5f,.5f),apply_one(14,pitch_,-.5f,.5f));
        e.support=1000.*gain*extend_*.30*std::sin(.5*x[b+3]);
    }
};

class Control {
    tide::Control base_;
    tide::History z_;
    Early early_;
    Planner planner_;
    Support stance_;
    tide::Drive drive_;
    const std::string mode_;
    const Options flags_;
    static std::string name(const std::string& s){return s.substr(0,s.find('@'));}
    static bool old(const std::string& s){return name(s)=="relay" || name(s)=="tide";}
public:
    explicit Control(const std::string& s):
        base_(old(s)?s:"relay"+s.substr(s.find('@'))),mode_(name(s)),
        flags_{mode_!="pose",mode_=="early" || mode_=="place" || mode_=="reach",
               mode_=="place" || mode_=="reach",mode_=="reach"}{
        if(!old(s) && mode_!="track" && mode_!="pose" && !flags_.advance)
            throw std::invalid_argument("Unknown Reach controller");
    }
    void reset() noexcept {
        base_.reset(); z_.reset(); early_.reset(); planner_.reset(); drive_.reset(); stance_.reset();
    }
    Effect step(const supermimic::G1LowState& s, supermimic::G1LowCmd& out,
                const supermimic::G1RealtimeController::Config& cfg, const std::array<float,999>& packet,
                uint64_t tick, uint64_t source, bool authorized) {
        const auto ref=out.q_des;
        Effect e;
        const auto baseline=base_.step(s,out,cfg,packet,tick,source,authorized);
        static_cast<span::Effect&>(e)=baseline;
        static_cast<tide::Trace&>(e)=baseline;
        const auto x=foresight::signals(s,ref,packet,tick*2000,source,
                              authorized && out.policy_seq && !out.estop_active,e.score);
        const bool allowed=e.enabled && e.near;
        e.early=early_.step(x,allowed && x[115]+e.actuator<60.f);
        e.chosen=e.adaptive.eta_ms;
        if(old(mode_))return e;
        z_.update(x);
        const auto& hit=(flags_.advance && e.adaptive.hit<0 && e.early.hit>=0) ? e.early:e.adaptive;
        e.applied_hit=hit.hit;e.chosen=hit.eta_ms;
        if(hit.hit>=0)e.dz=1000.*z_.predict(hit.eta_ms*.001);
        e.plan=planner_.step(x,hit.hit,hit.eta_ms,e.actuator,allowed,tick%10==0,e.lip,e,z_,flags_);
        const auto& m=e.plan;
        const auto tau=drive_.step(x,cfg,e.actuator,m.q,m.dq,m.ddq,allowed && m.stage);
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
        if(flags_.coordinate && allowed)stance_.apply(s,out,cfg,x,e);else stance_.reset();
        return e;
    }
};
} // namespace reach

