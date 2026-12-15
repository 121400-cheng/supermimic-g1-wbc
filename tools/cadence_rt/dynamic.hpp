#pragma once

// G1 Cadence SIL only, one call per joint per 2 ms. This replaces DriveStress.
// ServoStress still owns position play and external passive friction. No passive
// torque is injected here. A zero motor time constant disables bandwidth lag.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <stdexcept>
#include <string>

namespace cadence {

class Dynamic {
public:
    struct Stats {
        std::uint64_t joint_ticks{}, invalid_inputs{}, friction_active{}, thermal_active{},
                      thermal_clipped{}, speed_clipped{}, dynamic_clipped{};
        double loss_proxy_j{}, peak_heat{}, peak_output_ratio{}, min_bandwidth_scale{1},
               min_thermal_scale{1}, min_speed_scale{1};
    };
    struct Sample {
        double loss_nm{}, heat_before{}, thermal_scale{1}, speed_scale{1}, bandwidth_scale{1};
        double alpha{1}, filtered{}, heat_after{};
    };
    static constexpr double dt = .002;
    // Relative weights only, frozen from the historical right-leg A fit. See
    // tools/cadence_drive.py. They do not convert angle errors to motor torque.
    static constexpr std::array<double,6> friction{
        .983910, .737370, .908414, 1.350000, 1.350000, 1.015835};
    static constexpr std::array<double,6> lag{
        1.168198, 1.350000, .899258, .790392, 1.144527, .659319};

    void configure(const std::string& profile) {
        if (profile != "nominal" && profile != "dynamic")
            throw std::invalid_argument("Cadence expects nominal or dynamic drive");
        enabled_ = profile == "dynamic";
        reset();
    }
    void reset() noexcept {
        joints_ = {};
        stats_ = {};
        last_ = {};
    }
    const Stats& stats() const noexcept { return stats_; }
    const Sample& last() const noexcept { return last_; }

    double apply(std::size_t joint, double limited, double velocity, double limit,
                 double previous, double alpha) noexcept {
        ++stats_.joint_ticks;
        auto& r = last_;
        r = {};
        if (joint >= joints_.size() || !std::isfinite(limited) || !std::isfinite(velocity) ||
            !std::isfinite(limit) || !(limit>0) || std::abs(limited)>limit ||
            !std::isfinite(previous) || !(alpha>0 && alpha<=1)) {
            ++stats_.invalid_inputs;
            return 0;
        }
        r.alpha = alpha;
        if (!enabled_) {
            // Match the previous nominal control path including rounding order.
            r.filtered = alpha == 1.0 ? limited : previous + alpha * (limited - previous);
            stats_.peak_output_ratio = std::max(stats_.peak_output_ratio, std::abs(r.filtered)/limit);
            return r.filtered;
        }

        auto& h = joints_[joint];
        r.heat_before = h.heat();
        const double hot = std::clamp((r.heat_before-.04)/.16, 0., 1.);
        const double effort = std::abs(limited)/limit;
        const double speed = std::abs(velocity);
        const double drag = joint<12 ? friction[joint%6] : 1.;
        const double slow = joint<12 ? lag[joint%6] : 1.;

        // Load-dependent transmission loss, motoring only. Apply it once to the
        // requested effort, never to the stored previous torque or to braking.
        double target = limited;
        if (limited*velocity > 0) {
            r.loss_nm = std::abs(limited)*(.03*drag)*(.4+.6*effort)*std::tanh(speed/.4);
            target -= std::copysign(r.loss_nm, limited);
            stats_.friction_active += r.loss_nm>1e-9;
            stats_.loss_proxy_j += r.loss_nm*speed*dt;
        }

        // Scale the original pole in continuous time. Only one filter executes.
        if (alpha != 1.) {
            r.bandwidth_scale = 1./(1.+slow*(.28*effort+.20*hot));
            if (r.bandwidth_scale < 1.)
                r.alpha = -std::expm1(std::log1p(-alpha)*r.bandwidth_scale);
        }
        stats_.min_bandwidth_scale = std::min(stats_.min_bandwidth_scale,r.bandwidth_scale);
        r.filtered = r.alpha == 1. ? target : previous + r.alpha*(target-previous);

        // Recheck sign after filtering. A changed envelope also limits old
        // torque during a command reversal. Speed and heat are separate caps.
        if (r.filtered*velocity > 0)
            r.speed_scale -= .35*std::clamp((speed-4.)/12.,0.,1.);
        r.thermal_scale -= .25*hot;
        const double cap = limit*std::min(r.thermal_scale,r.speed_scale);
        const double applied = std::clamp(r.filtered,-cap,cap);
        stats_.thermal_active += r.thermal_scale < 1.;
        stats_.thermal_clipped += std::abs(r.filtered)>limit*r.thermal_scale;
        stats_.speed_clipped += std::abs(r.filtered)>limit*r.speed_scale;
        stats_.dynamic_clipped += std::abs(r.filtered)>cap;
        stats_.min_speed_scale = std::min(stats_.min_speed_scale,r.speed_scale);
        stats_.min_thermal_scale = std::min(stats_.min_thermal_scale,r.thermal_scale);

        // Deliberately accelerated, normalized two-pole load history, cold on
        // reset. No temperature units or claim of measured thermal constants.
        const double ratio = applied/limit;
        h.fast += fast_alpha_*(ratio*ratio-h.fast);
        h.slow += slow_alpha_*(h.fast-h.slow);
        r.heat_after = h.heat();
        stats_.peak_heat = std::max(stats_.peak_heat,r.heat_after);
        stats_.peak_output_ratio = std::max(stats_.peak_output_ratio,std::abs(ratio));
        return applied;
    }

    double step(int joint, double limited, double velocity, double limit,
                double previous, double alpha) noexcept {
        return apply(static_cast<std::size_t>(joint), limited, velocity, limit, previous, alpha);
    }

    void write_report(std::ostream& out) const {
        const auto& x = stats_;
        const auto precision = out.precision(17);
        out << "{\"schema\":1,\"profile\":\"" << (enabled_ ? "dynamic" : "nominal")
            << "\",\"joint_ticks\":" << x.joint_ticks << ",\"invalid_inputs\":" << x.invalid_inputs
            << ",\"friction_active\":" << x.friction_active << ",\"loss_proxy_j\":" << x.loss_proxy_j
            << ",\"min_bandwidth_scale\":" << x.min_bandwidth_scale << ",\"peak_heat\":" << x.peak_heat
            << ",\"min_thermal_scale\":" << x.min_thermal_scale << ",\"min_speed_scale\":" << x.min_speed_scale
            << ",\"thermal_active\":" << x.thermal_active << ",\"thermal_clipped\":" << x.thermal_clipped
            << ",\"speed_clipped\":" << x.speed_clipped << ",\"dynamic_clipped\":" << x.dynamic_clipped
            << ",\"peak_output_ratio\":" << x.peak_output_ratio << "}\n";
        out.precision(precision);
    }
private:
    struct History {
        double fast{}, slow{};
        double heat() const noexcept { return .7*fast+.3*slow; }
    };
    bool enabled_{};
    std::array<History,29> joints_{};
    const double fast_alpha_ = -std::expm1(-dt/.35);
    const double slow_alpha_ = -std::expm1(-dt/2.);
    Stats stats_{};
    Sample last_{};
};
}  // namespace cadence
