#pragma once

#include "g1_realtime_controller.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace pivot {

struct ImpedanceOutput {
    std::array<float, 29> kp_scale{}, kd_scale{}, bias{};
    float severity{};

    ImpedanceOutput() noexcept {
        kp_scale.fill(1.f);
        kd_scale.fill(1.f);
    }
};

// Single-leg 500 Hz impedance pulse. Only the upstream confirmed event arms
// the pulse. Continued classifier confidence alone cannot restart or extend it.
class Impedance {
    static constexpr std::array<int, 3> axes{0, 3, 4}; // hip pitch, knee, ankle pitch
    static constexpr std::array<float, 3> reduction{.10f, .16f, .18f};
    int foot_ = -1;
    unsigned age_{}, weak_{};
    float strength_{};
    bool releasing_{};

public:
    void reset() noexcept { *this = Impedance{}; }

    ImpedanceOutput step(const supermimic::G1LowState& state,
                         const supermimic::G1LowCmd& nominal, int hit,
                         const std::array<float, 2>& score, bool enabled) noexcept {
        ImpedanceOutput out;
        if (!enabled || nominal.estop_active || hit < -1 || hit > 1 ||
            !(score[0] >= 0.f && score[0] <= 1.f && score[1] >= 0.f && score[1] <= 1.f)) {
            reset();
            return out;
        }
        if (foot_ < 0) {
            if (hit < 0) return out;
            foot_ = hit;
        }
        const int base = 6 * foot_;
        // Position error plus the next 20 ms of relative motion. The residual
        // is a demand proxy, not a contact-force measurement. A held target
        // pushing against a blocked joint builds more release than free motion.
        float load = 0.f;
        for (int axis : axes) {
            const int j = base + axis;
            const float e = nominal.q_des[j] - state.q[j];
            const float v = nominal.dq_des[j] - state.dq[j];
            const float predicted = e + .020f * v;
            if (!std::isfinite(e) || !std::isfinite(v) || !std::isfinite(predicted)) {
                reset();
                return out;
            }
            load = std::max(load, .5f * (std::abs(e) + std::abs(predicted)));
        }
        const float confidence = score[foot_];
        weak_ = confidence < .4f ? weak_ + 1 : 0;
        // At most 48 ms of active adaptation followed by <= 20 ms of return.
        // Release on three weak observations or a switch of the striking leg.
        releasing_ |= age_ >= 24 || weak_ >= 3 || (hit >= 0 && hit != foot_);
        const float duration = std::min(1.f, static_cast<float>(age_ + 1) / 8.f);
        const float pressure = std::clamp((load - .015f) / .35f, 0.f, 1.f);
        const float target = releasing_ ? 0.f : pressure * confidence * (.55f + .45f * duration);
        ++age_;
        strength_ += std::clamp(target - strength_, -.1f, .2f);
        if (releasing_ && strength_ <= 1e-6f) {
            reset();
            return out;
        }
        // Contract both terms equally to preserve the nominal PD cancellation
        // and sign at ANY plant state, including across transport delay.
        // The preview controller owns position offsets. Feed-forward is unchanged.
        out.severity = strength_;
        for (unsigned i = 0; i < axes.size(); ++i) {
            const int j = base + axes[i];
            out.kp_scale[j] = out.kd_scale[j] = 1.f - reduction[i] * strength_;
        }
        return out;
    }
};

} // namespace pivot
