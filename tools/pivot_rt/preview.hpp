#pragma once

#include "g1_odometry.hpp"
#include "heading_hold.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>

namespace pivot {

struct PreviewOutput {
    std::array<float, 29> bias{};
    int phase{};
    float lateral{}, prediction{};  // m, positive left
};

// Short, straight walks. Infer support from sole kinematics, never from a
// simulator contact flag. Replan the first swing target on every fresh packet.
class Preview {
    static auto names() {
        std::array<std::string, 29> result{};
        constexpr const char* part[] = {"hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"};
        for (int i = 0; i < 12; ++i)
            result[i] = std::string(i < 6 ? "left_" : "right_") + part[i % 6] + "_joint";
        return result;
    }
    supermimic::G1Odometry odom_;
    supermimic::HeadingHold heading_;
    std::uint64_t last_{};
    bool have_stamp_{};
    int support_{-1}, candidate_{-1}, phase_{};
    double dwell_{}, stance_{}, period_{.28}, age_{}, y_{}, vy_{}, invalid_{};
    std::array<double, 2> swing_{};
    PreviewOutput previous_{};

    void disarm() noexcept {
        phase_ = 0;
        age_ = 0;
        swing_ = {};
        previous_ = {};
    }

    void slew(PreviewOutput& result, double target, double dt) noexcept {
        for (int foot = 0; foot < 2; ++foot) {
            const double desired = foot != support_ ? target : 0.;
            const double limit = .32*dt;
            swing_[foot] += std::clamp(desired - swing_[foot], -limit, limit);
            result.bias[6*foot + 1] = static_cast<float>(swing_[foot]);
            result.bias[6*foot + 5] = -result.bias[6*foot + 1];
        }
    }

    void observe(double left_weight, double dt) noexcept {
        stance_ += dt;
        const int foot = left_weight > .82 ? 0 : left_weight < .18 ? 1 : -1;
        if (foot != candidate_) dwell_ = 0;
        candidate_ = foot;
        dwell_ += dt;
        if (foot < 0 || foot == support_ || dwell_ < .016) return;
        if (support_ >= 0) {
            if (stance_ < .14) return;
            if (stance_ < .44) period_ += .25 * (std::clamp(stance_, .22, .36) - period_);
            if (phase_) ++phase_;
        }
        support_ = foot;
        stance_ = 0;
    }

    // Lateral DCM evolves as xi' = p + exp(omega*T)*(xi-p). At the first
    // touchdown let e be the error relative to periodic alternating support.
    // For the next two landings, e2=a*e-b*u, e3=a*e2-b*v with b=a-1.
    // Minimize e2^2 + e3^2 + lambda*(u^2+v^2), then apply only u. Eliminate v
    // analytically. Regularization and a small trust region leave gait to RL.
    static double first_shift(double e, double a) noexcept {
        constexpr double lambda = 18.;
        const double b = a - 1;
        const double weight = 1 + a*a*lambda/(lambda + b*b);
        return weight*b*a*e/(lambda + weight*b*b);
    }

public:
    Preview() : odom_(names()) {}
    void reset() noexcept {
        heading_.reset();
        last_ = 0;
        have_stamp_ = false;
        support_ = candidate_ = -1;
        period_ = .28;
        dwell_ = stance_ = y_ = vy_ = invalid_ = 0;
        disarm();
    }

    PreviewOutput step(const supermimic::G1LowState& state, int hit, bool enabled) noexcept {
        const auto stamp = state.timestamp_us;
        if (!enabled) disarm();
        if (have_stamp_ && stamp == last_) return previous_;
        if (have_stamp_ && (stamp < last_ || stamp - last_ > 10000)) {
            reset();
            return {};
        }
        const double dt = have_stamp_ ? (stamp - last_) * 1e-6 : 0.;
        last_ = stamp;
        have_stamp_ = true;
        const auto& g = state.projected_gravity;
        const auto finite = [](float x){ return std::isfinite(x); };
        if (!(g[2] < -.82f && std::abs(g[0]*g[0]+g[1]*g[1]+g[2]*g[2]-1) < .09f)
            || !std::all_of(state.imu_ang_vel.begin(), state.imu_ang_vel.end(), finite)
            || !std::all_of(state.q.begin(), state.q.begin()+12, finite)
            || !std::all_of(state.dq.begin(), state.dq.begin()+12, finite)) {
            reset();
            return {};
        }
        heading_.update(state, {});
        const auto est = odom_.estimate(state);
        if (!est.valid) {
            // A collision can invalidate the stationary-foot assumption for
            // a few samples. Hold phase, decay the bias and never extrapolate
            // missing velocity. Do not lose an impact on that very sample.
            invalid_ += dt;
            candidate_ = -1;
            dwell_ = 0;
            if (invalid_ > .016001) {
                disarm();
                support_ = -1;
                stance_ = vy_ = 0;
                return {};
            }
        } else {
            invalid_ = 0;
            observe(est.left_weight, dt);
        }
        const auto yaw = heading_.relative_yaw();
        const double c = std::cos(yaw), s = std::sin(yaw);
        if (est.valid) {
            const double vy = std::clamp(c*est.vy + s*est.vx, -.8, .8);
            // Limit innovations at heel strikes and reject large transient slips.
            vy_ += dt/(.034 + dt) * std::clamp(vy - vy_, -.28, .28);
            y_ = std::clamp(y_ + dt*vy_, -.35, .35);
        }
        if (!enabled) return {};
        if (!phase_ && (hit == 0 || hit == 1)) {
            if (support_ < 0) support_ = 1 - hit;
            phase_ = 1;
            age_ = 0;
        }
        PreviewOutput result;
        result.lateral = static_cast<float>(y_);
        if (!phase_) return previous_ = result;
        age_ += dt;
        if (!est.valid) {
            slew(result, 0., dt);
            result.phase = std::min(phase_, 3);
            return previous_ = result;
        }
        const bool fading = phase_ > 3 || age_ >= .96 || stance_ > .50;
        const auto p = odom_.contact_positions(state)[support_];
        const double side = c*p.y + s*p.x;
        const double omega = std::sqrt(9.81/est.height);
        const double a = std::exp(omega*period_);
        const double t = std::clamp(period_ - stance_, .02, period_);
        // Future footprints alternate about a slowly recentering path.
        // Half-width is 95 mm. Blend in 20% of integrated path error to
        // avoid feeding the entire drift of contact odometry to the policy.
        const double next = side + std::exp(omega*t)*(vy_/omega - side);
        const double target = (support_ == 0 ? -.095 : .095)*(a-1)/(a+1);
        const double e = next - target + .2*y_;
        result.prediction = static_cast<float>(e);
        const double residual = e - std::clamp(e, -.035, .035);
        const double confidence = std::clamp((est.clearance - .006)/.030, 0., 1.);
        const double gain = (phase_ == 1 ? 1. : phase_ == 2 ? .80 : .55)
                            * confidence * std::clamp((.96 - age_)/.14, 0., 1.);
        const double roll = std::clamp(.18*first_shift(residual, a)/est.height, -.009, .009);
        slew(result, fading ? 0. : roll*gain, dt);
        if (fading && swing_[0] == 0 && swing_[1] == 0) disarm();
        result.phase = std::min(phase_, 3);
        return previous_ = result;
    }
};

}  // namespace pivot
