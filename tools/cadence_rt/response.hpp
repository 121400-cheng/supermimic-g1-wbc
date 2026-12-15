#pragma once
#include "../pivot_rt/reflex.hpp"
#include "calibrated.hpp"
#include <stdexcept>

namespace cadence {

// An impulse may take 24 control ticks and another 10 ticks to release.
// Move the original side, not a stale target, across the handoff. Preview
// replans from the current packet and keeps tracking odometry while waiting.
struct Owners {
    int unload{-1}, begin_preview{-1};
    bool pending{}, protected_preview{};
};

class Handoff {
    int side_{-1}, remaining_{};
public:
    void reset() noexcept { side_=-1; remaining_=0; }
    Owners step(int hit, bool available, bool preview_active) noexcept {
        Owners o;
        if (!available) { reset(); return o; }
        if (hit >= 0) {
            if (preview_active) o.protected_preview=true;
            else {
                o.unload=hit;
                side_=hit;
                remaining_=34;
            }
        }
        if (remaining_>0) {
            --remaining_;
            o.pending=true;
        } else if (side_>=0) {
            o.begin_preview=side_;
            reset();
        }
        return o;
    }
};

struct Effect : pivot::Effect {
    std::array<float,2> calibrated{};
    int raw{-1}, filtered{-1}, handoff{-1};
    bool pending{}, suppressed{};
};

class Response {
    pivot::Fast fast_;
    Calibrated calibrated_;
    pivot::Gate raw_gate_, filtered_gate_;
    pivot::Preview preview_;
    pivot::Impedance impedance_;
    Handoff handoff_;
    std::array<float,29> previous_{};
    int near_{};
    bool active_{};
    const bool use_filter_, sequential_, gains_, preview_on_;

public:
    explicit Response(const std::string& name) :
      use_filter_(name=="filtered" || name=="cadence"),
      sequential_(name=="stagger" || name=="cadence"),
      gains_(use_filter_ || sequential_ || name=="pivot"),
      preview_on_(gains_ || name=="preview") {
        if (!preview_on_ && name!="relay") throw std::invalid_argument("Unknown Cadence arm");
    }

    void reset() noexcept {
        fast_.reset(); calibrated_.reset(); preview_.reset(); impedance_.reset();
        previous_={}; near_=0; raw_gate_={}; filtered_gate_={}; active_=false;
        handoff_.reset();
    }

    Effect step(const supermimic::G1LowState& s, supermimic::G1LowCmd& out,
                const supermimic::G1RealtimeController::Config& cfg, const std::array<float,999>& x,
                uint64_t tick, bool authorized) {
        Effect e;
        e.score=fast_.step(s,previous_);
        e.calibrated=calibrated_.step(e.score);
        for (float value:e.calibrated)
            if (!(value>=0 && value<=1)) throw std::runtime_error("Invalid contact estimate");
        if (near_) --near_;
        if (tick%10==0 && x[997]<x[998] && x[997]<.40f && x[998]>-.34f) near_=120;
        const bool enabled=authorized && out.policy_seq && !out.estop_active &&
            s.projected_gravity[2]<-.64f && x[930]>.34f && x[930]<1.18f;
        const int foot=e.score[1]>e.score[0];
        e.raw=raw_gate_.step(e.score, enabled && near_, true);
        // Keep independent refractory states. A rejected false alarm must
        // never prevent a subsequent valid alarm under the learned policy.
        e.filtered=filtered_gate_.step(e.score, enabled && near_ && e.calibrated[foot]>=threshold, true);
        e.hit=use_filter_ ? e.filtered : e.raw;
        const Owners o=sequential_ ? handoff_.step(e.hit,enabled,active_) : Owners{e.hit,e.hit};
        e.pending=o.pending;
        e.suppressed=o.protected_preview;
        e.handoff=sequential_ ? o.begin_preview : -1;
        const auto g=impedance_.step(s,out,o.unload,e.score,gains_ && enabled);
        const auto p=preview_.step(s,o.begin_preview,preview_on_ && enabled);
        e.phase=p.phase;
        e.lateral=p.lateral;
        e.prediction=p.prediction;
        active_=enabled && p.phase>0;
        e.strength=g.severity;
        if (enabled) for (int j=0; j<12; ++j) {
            if (g.kp_scale[j]==1.f && p.bias[j]==0.f && g.bias[j]==0.f) continue;
            if (!(out.kp[j]>0 && g.kp_scale[j]>=.82f && g.kp_scale[j]<=1.f &&
                  g.kd_scale[j]==g.kp_scale[j] && std::isfinite(p.bias[j]+g.bias[j])))
                throw std::runtime_error("Invalid correction");
            out.kp[j] *= g.kp_scale[j];
            out.kd[j] *= g.kd_scale[j];
            e.gain_cut=std::max(e.gain_cut,1.f-g.kp_scale[j]);
            const auto b=pivot::project(out.kp[j],out.kd[j],out.q_des[j]-s.q[j],s.dq[j],
                                        cfg.torque_limit[j],p.bias[j]+g.bias[j]);
            e.bias=std::max(e.bias,std::abs(b));
            out.q_des[j]+=b;
            const float t=out.kp[j]*(out.q_des[j]-s.q[j])-out.kd[j]*s.dq[j];
            out.tau_total[j]=std::clamp(t,-cfg.torque_limit[j],cfg.torque_limit[j]);
        }
        if (sequential_ && e.gain_cut>0 && e.bias>0) throw std::logic_error("Simultaneous corrections");
        previous_=out.q_des;
        return e;
    }
};
} // namespace cadence
