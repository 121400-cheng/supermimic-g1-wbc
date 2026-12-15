#pragma once
// Simulation-only supervisory handover. The remote path is never rearmed.
// On a policy-age trip the independent local branch can run only when it was
// explicitly authorized and armed BEFORE the trip. All other faults latch damping.
#include "../foresight_watch/drive.hpp"
#include "command_transport.hpp"
#include <fstream>
#include <cstdlib>
#include <string>
#include <memory>
#include <cmath>
#include <array>

namespace arc_recovery {
using namespace supermimic;
using namespace foresight::watch;
using Packet=CommandTransport::Packet;
using Config=G1RealtimeController::Config;

inline bool valid(const G1LowState& s, uint64_t now){
    if(s.timestamp_us!=now) return false;
    float norm=0;
    for(float g:s.projected_gravity) norm+=g*g;
    if(!(norm>.96f && norm<1.04f)) return false;
    for(float rate:s.imu_ang_vel) if(!(std::abs(rate)<15)) return false;
    for(int i=0;i<kNumJoints;++i)
        if(!(std::abs(s.q[i])<4 && std::abs(s.dq[i])<48)) return false;
    return true;
}

inline G1LowCmd damping(float kd){
    G1LowCmd cmd{};
    cmd.kd.fill(kd);
    cmd.estop_active=true;
    return cmd;
}

// Local PD loop at 500 Hz. Scale P and D together so the requested torque at
// the measured joint state is bounded; the real simulated actuator still clips.
inline int project(G1LowCmd& c,const G1LowState& s,const Config& cfg){
    int n=0;
    for(int i=0;i<kNumJoints;++i){
        if(!(std::isfinite(c.q_des[i]) && c.kp[i]>0 && std::isfinite(c.kp[i])
            && c.kd[i]>0 && std::isfinite(c.kd[i]) && c.dq_des[i]==0 && c.tau_ff[i]==0
            && cfg.torque_limit[i]>0 && std::isfinite(cfg.torque_limit[i]))) return -1;
        const float tau=c.kp[i]*(c.q_des[i]-s.q[i])-c.kd[i]*s.dq[i];
        if(!std::isfinite(tau)) return -1;
        const float cap=.80f*cfg.torque_limit[i];
        const float ratio=std::abs(tau)>cap ? cap/std::abs(tau) : 1.f;
        n+=ratio<1;
        c.kp[i]*=ratio;
        c.kd[i]*=ratio;
        c.tau_total[i]=tau*ratio;
    }
    return n;
}

class Controller {
    std::string mode_,fault_;
    std::ofstream log_;
    Drive remote_{8'000'000};
    Packet output_{};
    std::unique_ptr<OnnxPolicyRunner> net_;
    std::unique_ptr<G1RealtimeController> local_;
    bool armed_{},expired_{};
    std::array<float,29> captured_{};
    int previous_{-1}, trigger_{-1};
    const char* latch_{};
    static const char* setting(const char* name) {
        const char* value=std::getenv(name);
        if(!value || !*value) throw std::invalid_argument(name);
        return value;
    }

    static Time remote_clock(Time elapsed_us) {
        return epoch + elapsed_us * 1000 + 8'250'000 + elapsed_us / 10;
    }
    void stop(const char* reason) {
        if(!latch_) latch_=reason;
    }

    G1LowCmd pose(const G1LowState& s,const Config& cfg){
        G1LowCmd c{};
        c.q_des=captured_;
        c.kp=cfg.kp;
        c.kd=cfg.kd;
        const float p=std::clamp(.5f*s.projected_gravity[0]+.07f*s.imu_ang_vel[1],-.12f,.12f);
        const float r=std::clamp(-.4f*s.projected_gravity[1]+.06f*s.imu_ang_vel[0],-.09f,.09f);
        for(int j=0;j<12;++j){
            c.kp[j]*=2.6f;
            c.kd[j]*=1.6f;
        }
        for(int i:{0,6}){
            c.q_des[i]+=p;
            c.q_des[i+1]+=r;
            c.q_des[i+4]+=.6f*p;
            c.q_des[i+5]+=.5f*r;
        }
        return c;
    }
public:
    explicit Controller(const Config& cfg):mode_(setting("ARC_MODE")),fault_(setting("ARC_FAULT")),
            log_(setting("ARC_AUDIT")){
        log_.exceptions(std::ios::badbit|std::ios::failbit);
        log_<<"tick,armed,expired,local,damp,reason,projected,age_us,max_ratio\n";
        if(fault_!="normal" && fault_!="nan" && fault_!="imu" && fault_!="stale" &&
           fault_!="estop" && fault_!="revoke" && fault_!="deny" && fault_!="bus_stop")
            throw std::invalid_argument("Unknown injected condition");
        if(mode_=="blind" || mode_=="blind3" || mode_=="blind5"){
            net_=std::make_unique<OnnxPolicyRunner>(setting("ARC_NET"));
            if(net_->is_perceptive()) throw std::runtime_error("Expected proprioception-only ONNX");
            local_=std::make_unique<G1RealtimeController>(*net_,cfg);
        } else if(mode_!="pose" && mode_!="damp") throw std::runtime_error("Unknown branch");
    }
    const Packet& apply(int k,Packet rx,const Config& cfg,G1LowState s){
        const uint64_t now=k*2000ULL;
        const bool blocked=k>=800 && k<827;
        if(k==865){
            if(fault_=="nan") s.q[0]=NAN;
            if(fault_=="imu") s.projected_gravity.fill(0);
            if(fault_=="bus_stop") rx.cmd.estop_active=true;
            if(fault_=="stale") s.timestamp_us-=2000;
            if(fault_=="estop") stop("external_estop");
            if(fault_=="revoke") stop("revoked");
        }
        if(rx.cmd.estop_active) stop("upstream_estop");
        if(k!=previous_+1) stop("local_clock");
        previous_=k;
        if(!valid(s,now) && mode_!="damp") stop("sensor");
        if(!expired_){
            if(!rx.cmd.policy_seq && !blocked) output_=rx;
            else{
                const Stamp incoming{rx.seq,rx.cmd.policy_seq,remote_clock(rx.source_us),remote_clock(rx.sent_us)};
                const auto decision=remote_.poll(epoch+k*2*ms,blocked?nullptr:&incoming);
                if(decision==Verdict::accept) output_=rx;
                else if(decision==Verdict::damp){
                    expired_=true;
                    trigger_=k;
                    if(std::string(remote_.reason())!="expired_hold" || !armed_) stop("remote_stop");
                } else if(decision==Verdict::hold && blocked && now-output_.sent_us>=20000 &&
                    mode_!="damp" && fault_!="deny" && !latch_) armed_=true;
            }
        }
        int projected=0;
        float peak=0;
        if(expired_ && !latch_){
            if(s.projected_gravity[2]>-.70f) stop("tilt");
            const int limit=mode_=="blind5"?2500:(mode_=="blind3"?1500:850);
            if(k>=trigger_+limit) stop("local_deadline");
        }
        if(expired_ && !latch_){
            if(k==trigger_){
                captured_=s.q;
                if(local_) local_->reset(s);
            }
            auto c=local_ ? local_->step_sim_500hz(s,Command4D{0,0,0,.73f},nullptr,now) : pose(s,cfg);
            const auto source=local_?local_->action_source_us():now;
            if(c.estop_active || source>now || now-source>=20000) stop("local_watchdog");
            else if((projected=project(c,s,cfg))<0) stop("bad_command");
            else{
                for(int i=0;i<kNumJoints;++i)
                    peak=std::max(peak,std::abs(c.tau_total[i])/cfg.torque_limit[i]);
                output_={c,source,now,0};
            }
        }
        if(latch_) output_={damping(cfg.kd_estop),now,now,0};
        if(k>=800) log_<<k<<','<<armed_<<','<<expired_<<','<<(expired_&&!latch_)<<','<<(latch_!=nullptr)
           <<','<<(latch_?latch_:"none")<<','<<projected<<','<<now-output_.source_us<<','<<peak<<'\n';
        return output_;
    }
    bool done(int k) const noexcept {return k+1>=815+2500;}
};
} // namespace arc_recovery
