#include "impedance.hpp"

#include <cassert>
#include <limits>
#include <random>

namespace {
using supermimic::G1LowState;
using supermimic::G1LowCmd;
using pivot::Impedance;
using pivot::ImpedanceOutput;
constexpr std::array<float, 2> high{1.f,1.f};

void neutral(const ImpedanceOutput& out) {
    assert(out.severity == 0.f);
    for (int i = 0; i < 29; ++i) {
        assert(out.kp_scale[i] == 1.f);
        assert(out.kd_scale[i] == 1.f);
        assert(out.bias[i] == 0.f);
    }
}

void slew_and_reset() {
    G1LowCmd cmd{};
    cmd.q_des.fill(1.f);
    G1LowState s{};
    Impedance unit;
    for (int i = 0; i < 50; ++i) neutral(unit.step(s, cmd, -1, high, true));
    neutral(unit.step(s, cmd, 1, high, false));
    float prev = 0;
    // Duplicate alarms inside a pulse cannot extend the active period.
    for (int tick = 0; tick < 36; ++tick) {
        const auto y = unit.step(s, cmd, tick < 24 ? 0 : -1, high, true);
        assert(y.severity - prev <= .200001f && y.severity - prev >= -.100001f);
        assert(y.severity >= 0.f && y.severity <= 1.f);
        if (tick == 0) assert(y.severity > 0.f);
        if (tick >= 7 && tick < 24) assert(y.severity == 1.f);
        if (tick >= 24) assert(y.severity <= prev);
        if (tick >= 33) neutral(y);
        prev = y.severity;
    }
    unit.step(s, cmd, 0, high, true);
    unit.reset();
    neutral(unit.step(s, cmd, -1, high, true));
    for (int i = 0; i < 10; ++i) unit.step(s, cmd, 0, high, true);
    cmd.estop_active = true;
    neutral(unit.step(s, cmd, 1, high, true));
    cmd.estop_active = false;
    neutral(unit.step(s, cmd, -1, high, true));
    unit.step(s, cmd, 1, high, true);
    neutral(unit.step(s, cmd, -1, high, false));
    neutral(unit.step(s, cmd, -1, high, true));
    neutral(unit.step(s, cmd, 2, high, true));
    neutral(unit.step(s, cmd, 0, {std::numeric_limits<float>::quiet_NaN(), 0.f}, true));
    s.dq[10] = std::numeric_limits<float>::infinity();
    neutral(unit.step(s, cmd, 1, high, true));
}

void adaptation_and_release() {
    auto level = [](float q, float v, float confidence, int count) {
        G1LowState s{};
        G1LowCmd cmd{};
        cmd.q_des[3] = q;
        s.dq[3] = v;
        Impedance unit;
        ImpedanceOutput out;
        for (int i = 0; i < count; ++i)
            out = unit.step(s, cmd, i ? -1 : 0, {confidence, 0.f}, true);
        return out.severity;
    };
    assert(level(.01f, 0.f, 1.f, 10) == 0.f);
    assert(level(.10f, 0.f, 1.f, 10) < level(.20f, 0.f, 1.f, 10));
    assert(level(.2f, 3.f, 1.f, 10) < level(.2f, -3.f, 1.f, 10));
    assert(level(.2f, 0.f, .65f, 10) < level(.2f, 0.f, .95f, 10));
    assert(level(.1f, 0.f, 1.f, 3) < level(.1f, 0.f, 1.f, 8));
    G1LowState s{};
    G1LowCmd cmd{};
    cmd.q_des.fill(.5f);
    for (bool switch_leg : {false, true}) {
        Impedance unit;
        for (int i = 0; i < 8; ++i) unit.step(s, cmd, i ? -1 : 0, high, true);
        for (int i = 0; i < 12; ++i) {
            auto confidence = switch_leg || i >= 3 ? high : std::array<float,2>{};
            const auto out = unit.step(s, cmd, switch_leg && !i ? 1 : -1, confidence, true);
            assert(out.kp_scale[9] == 1.f);
            if (i >= 9) neutral(out);
        }
    }
}

void receiver_pd_contraction() {
    std::mt19937 seed(80034);
    std::uniform_real_distribution<float> draw(-1.f, 1.f);
    G1LowState s{};
    G1LowCmd cmd{};
    Impedance unit;
    for (int sample = 0; sample < 4096; ++sample) {
        const int leg = (sample / 16) % 2;
        if (!(sample % 16)) unit.reset();
        for (int i = 0; i < 29; ++i) {
            s.q[i] = draw(seed);
            s.dq[i] = 15.f * draw(seed);
            cmd.q_des[i] = draw(seed);
            cmd.dq_des[i] = 3.f * draw(seed);
            cmd.kp[i] = 70.f + 40.f * draw(seed);
            cmd.kd[i] = 4.f + 3.f * draw(seed);
        }
        const auto out = unit.step(s, cmd, sample % 16 ? -1 : leg, high, true);
        assert(out.severity > 0 && out.severity <= 1.f);
        for (int i = 0; i < 29; ++i) {
            const int axis = i - 6 * leg;
            const float fraction = axis == 0 ? .10f : axis == 3 ? .16f : axis == 4 ? .18f : 0.f;
            const float scale = out.kp_scale[i];
            assert(scale == out.kd_scale[i] && out.bias[i] == 0.f);
            assert(std::abs(scale - (1.f - fraction * out.severity)) <= 1e-6f);
            // The receiving servo uses a later measured state than the controller.
            const double dq = cmd.dq_des[i] - 15.f * draw(seed);
            const double q = cmd.q_des[i] - draw(seed);
            const double before = cmd.kp[i] * q + cmd.kd[i] * dq;
            const double after = (cmd.kp[i] * scale) * q + (cmd.kd[i] * scale) * dq;
            assert(std::abs(after - scale * before) <= 5e-5);
            assert(std::abs(after) <= std::abs(before) + 5e-5);
        }
    }
}
} // namespace

int main() {
    slew_and_reset();
    adaptation_and_release();
    receiver_pd_contraction();
}
