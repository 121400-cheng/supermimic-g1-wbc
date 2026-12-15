#pragma once
#include "fast.hpp"
#include "impedance.hpp"
#include "preview.hpp"

namespace pivot {
// Scores and event pulses are separate. A long plateau may generate at most
// one event until both feet have cleared and the refractory period expires.
class Gate {
    int cooldown_{}, clear_{};
    bool armed_{true};
public:
    int step(std::array<float,2> p, bool near, bool sample) noexcept {
        if (cooldown_) --cooldown_;
        if (!sample) return -1;
        if (std::max(p[0], p[1]) < .40f) {
            if (!armed_ && ++clear_ >= 2 && !cooldown_) armed_ = true;
            return -1;
        }
        clear_ = 0;
        int foot = p[1] > p[0];
        if (!near || !armed_ || !(p[foot] >= .80f && p[foot] - p[1-foot] > .20f)) return -1;
        cooldown_ = 50;
        armed_ = false;
        return foot;
    }
};

struct Effect {
    std::array<float,2> score{};
    int hit{-1}, phase{};
    float strength{}, bias{}, lateral{}, prediction{}, gain_cut{};
};

// Apply one common scale to both gains for the affected axis. Intersect
// feasible position offsets at the sensor state and a constant-speed endpoint.
// A zero bias always remains feasible. The receiver still uses its own state.
inline float project(float kp, float kd, float error, float dq, float limit, float bias) noexcept {
    float lo = -.012f, hi = .012f;
    for (float dt : {0.f, .020f}) {
        const float tau = kp * (error - dt*dq) - kd*dq;
        const float bound = std::max(.90f*limit, std::abs(tau));
        lo = std::max(lo, (-bound-tau)/kp);
        hi = std::min(hi, (bound-tau)/kp);
    }
    return std::clamp(bias, lo, hi);
}

class Reflex {
    Fast fast_;
    Gate gate_;
    Preview preview_;
    Impedance impedance_;
    std::array<float,29> previous_{};
    int near_{};
    bool coarse_, gain_, preview_on_;
public:
    explicit Reflex(const std::string& mode) :
        coarse_(mode=="coarse"), gain_(mode=="impedance" || mode=="pivot" || coarse_),
        preview_on_(mode=="preview" || mode=="pivot" || coarse_) {
        if (!gain_ && !preview_on_ && mode!="relay") throw std::invalid_argument("Unknown Pivot arm");
    }
    void reset() noexcept {
        fast_.reset(); preview_.reset(); impedance_.reset();
        previous_ = {}; gate_ = {}; near_ = 0;
    }
    Effect step(const supermimic::G1LowState& s, supermimic::G1LowCmd& out,
                const supermimic::G1RealtimeController::Config& cfg, const std::array<float,999>& x,
                uint64_t tick, bool authorized) {
        Effect e;
        e.score = fast_.step(s, previous_);
        if (near_) --near_;
        if (tick%10 == 0 && x[997] < x[998] && x[997] < .40f && x[998] > -.34f) near_ = 120;
        const bool enabled = authorized && out.policy_seq && !out.estop_active &&
            s.projected_gravity[2] < -.64f && x[930] > .34f && x[930] < 1.18f;
        e.hit = gate_.step(e.score, enabled && near_, !coarse_ || tick%10 == 0);
        const auto g = impedance_.step(s, out, e.hit, e.score, gain_ && enabled);
        const auto p = preview_.step(s, e.hit, preview_on_ && enabled);
        e.phase = p.phase;
        e.lateral = p.lateral;
        e.prediction = p.prediction;
        e.strength = g.severity;
        if (enabled) for (int j=0; j<12; ++j) {
            if (g.kp_scale[j] == 1.f && p.bias[j] == 0.f && g.bias[j] == 0.f) continue;
            if (!(out.kp[j]>0 && g.kp_scale[j]>=.82f && g.kp_scale[j]<=1.f &&
                  g.kd_scale[j]==g.kp_scale[j] && std::isfinite(p.bias[j]+g.bias[j])))
                throw std::runtime_error("Invalid correction");
            out.kp[j] *= g.kp_scale[j];
            out.kd[j] *= g.kd_scale[j];
            e.gain_cut = std::max(e.gain_cut, 1.f-g.kp_scale[j]);
            const auto b = project(out.kp[j],out.kd[j],out.q_des[j]-s.q[j],s.dq[j],
                                   cfg.torque_limit[j],p.bias[j]+g.bias[j]);
            e.bias = std::max(e.bias,std::abs(b));
            out.q_des[j] += b;
            const float t = out.kp[j]*(out.q_des[j]-s.q[j]) - out.kd[j]*s.dq[j];
            out.tau_total[j] = std::clamp(t,-cfg.torque_limit[j],cfg.torque_limit[j]);
        }
        previous_ = out.q_des;
        return e;
    }
};
} // namespace pivot
