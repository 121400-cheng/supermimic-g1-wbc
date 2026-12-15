#pragma once

#include "../cadence_rt/response.hpp"
#include "signals.hpp"
#include "forecast.hpp"
#include "lead.hpp"
#include <cmath>
#include <stdexcept>
#include <string>

namespace foresight {

struct Effect : cadence::Effect {
    std::array<float,2> risk{};
    int pulse{-1}, limited{};
    bool enabled{}, near{};
    float actuator{}, age{}, lift{}, lead{}, residual{};
};

// The pulse is emitted 16..40 ms before a possible onset. Account only for
// configured outbound latency here. Sensing delay is already in the model.
// Stay at peak across the middle of the window; return smoothly on a miss.
class Clearance {
    int side_{-1}, elapsed_{};
public:
    void reset() noexcept { side_=-1; elapsed_=0; }
    std::array<float,12> step(int pulse, bool valid, float actuator_ms) noexcept {
        std::array<float,12> y{};
        if (!valid) { reset(); return y; }
        if (pulse>=0 && pulse<2) { side_=pulse; elapsed_=0; }
        if (side_<0) return y;
        const float t=2.f*elapsed_++ + actuator_ms;
        if (t>=60.f) { reset(); return y; }
        const float a=std::clamp(std::min((t-8.f)/12.f,(60.f-t)/26.f),0.f,1.f);
        const float b=a*a*(3.f-2.f*a);
        const int j=6*side_;
        y[j]=-.0018f*b;
        y[j+3]=.006f*b;
        y[j+4]=-.0036f*b;
        return y;
    }
};

class Control {
    cadence::Response base_;
    Forecast forecast_;
    Lead drive_;
    Clearance toe_;
    int close_{};
    float outbound_{};
    bool lift_on_{}, lead_on_{}, residual_on_{};

    static std::string arm(const std::string& name) {return name.substr(0,name.find('@'));}
public:
    explicit Control(const std::string& name) : base_(arm(name)=="cadence" ? "cadence":"relay") {
        const auto mode=arm(name);
        if (name!=mode+"@0" && name!=mode+"@8") throw std::invalid_argument("Explicit delay budget required");
        outbound_=name.back()=='8' ? 8.f : 0.f;
        residual_on_=mode=="foresight";
        lift_on_=residual_on_ || mode=="combined" || mode=="predict";
        lead_on_=residual_on_ || mode=="combined" || mode=="compensate";
        if (!lift_on_ && !lead_on_ && mode!="relay" && mode!="cadence")
            throw std::invalid_argument("Unknown Foresight arm");
    }
    void reset() noexcept {
        close_=0; toe_.reset(); drive_.reset(); forecast_.reset(); base_.reset();
    }
    Effect step(const supermimic::G1LowState& s, supermimic::G1LowCmd& out,
                const supermimic::G1RealtimeController::Config& cfg, const std::array<float,999>& packet,
                uint64_t tick, uint64_t source, bool authorized) {
        Effect e;
        const auto target=out.q_des;
        static_cast<cadence::Effect&>(e)=base_.step(s,out,cfg,packet,tick,authorized);
        const auto x=signals(s,target,packet,tick*2000,source,
                            authorized && out.policy_seq && !out.estop_active,e.score);
        const auto f=forecast_.step(x);
        e.risk=f.scores;
        e.pulse=f.hit;
        e.actuator=outbound_;
        e.age=x[115];
        if (close_) --close_;
        if (tick%10==0 && packet[997]<packet[998] && packet[997]<.40f && packet[998]>-.34f) close_=120;
        e.near=close_>0;
        e.enabled=x[112]==1 && x[111]>=0 && x[111]<=20 && e.age>=0 && e.age+outbound_<60;
        if (!(e.pulse>=-1 && e.pulse<=1 && e.risk[0]>=0 && e.risk[0]<=1 && e.risk[1]>=0 && e.risk[1]<=1))
            throw std::runtime_error("Bad prediction");
        // Forecaster and age checks run in shadow even on the frozen controls.
        if (!lift_on_ && !lead_on_) return e;
        if (!e.enabled || !e.near) { toe_.reset(); drive_.reset(); return e; }
        const auto y=toe_.step(e.pulse,lift_on_,outbound_);
        const auto u=drive_.step(x,cfg,outbound_,e.pulse,residual_on_);
        for (int j=0;j<12;++j) {
            const float lead=lead_on_?u.lead[j]:0.f, residual=residual_on_?u.residual[j]:0.f;
            if (!(std::abs(lead)<=.006001f && std::abs(residual)<=.003001f && std::abs(y[j])<=.006001f))
                throw std::runtime_error("Invalid bounded correction");
            e.lift=std::max(e.lift,std::abs(y[j]));
            e.lead=std::max(e.lead,std::abs(lead));
            e.residual=std::max(e.residual,std::abs(residual));
            const float request=y[j]+lead+residual;
            if (request==0.f) continue;
            if (!(out.kp[j]>0.f && cfg.torque_limit[j]>0.f)) throw std::runtime_error("Invalid gains");
            const float bias=pivot::project(out.kp[j],out.kd[j],target[j]-s.q[j],s.dq[j],
                                            cfg.torque_limit[j],std::clamp(request,-.009f,.009f));
            e.limited+=std::abs(bias-request)>1e-7f;
            if (bias==0.f) continue;
            out.q_des[j]=target[j]+bias;
            e.bias=std::max(e.bias,std::abs(bias));
            const float tau=out.kp[j]*(out.q_des[j]-s.q[j])-out.kd[j]*s.dq[j];
            out.tau_total[j]=std::clamp(tau,-cfg.torque_limit[j],cfg.torque_limit[j]);
        }
        return e;
    }
};
} // namespace foresight
