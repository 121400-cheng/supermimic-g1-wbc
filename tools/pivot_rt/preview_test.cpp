#include "preview.hpp"

#include <cassert>
#include <limits>

using State = supermimic::G1LowState;
using pivot::Preview;
using pivot::PreviewOutput;

// Lift one leg, hold the other still. Neither measured nor simulated contact
// flags are passed to Preview, even in synthetic support-transition tests.
static State pose(int raised, int tick) {
    State state;
    state.timestamp_us = static_cast<uint64_t>(tick) * 2000;
    state.q[raised*6+3] = 1.f;
    state.q[raised*6+4] = -1.f;
    return state;
}

static void off(const PreviewOutput& o) {
    assert(!o.phase);
    for (float value : o.bias) assert(value == 0);
}

static void mirrored_sequence(Preview& model, Preview& mirror) {
    PreviewOutput prev{};
    bool changed[4]{};
    int greatest = 0;
    for (int k = 0; k < 530; ++k) {
        const int foot = (k/140)%2;
        const int hit = k == 20 || k == 220 ? foot : -1;
        auto l = model.step(pose(foot, k), hit, true);
        auto r = mirror.step(pose(1-foot, k), hit < 0 ? -1 : 1-hit, true);
        assert(l.phase == r.phase && l.phase >= 0 && l.phase <= 3);
        assert(std::abs(l.prediction+r.prediction) < 1e-6f);
        assert(std::abs(l.lateral+r.lateral) < 1e-6f);
        for (int j = 0; j < 29; ++j) {
            assert(std::abs(l.bias[j]) <= .009001f);
            assert(std::abs(l.bias[j]-prev.bias[j]) <= .000641f);
            if (j < 12) assert(std::abs(l.bias[j]+r.bias[(j+6)%12]) < 1e-6f);
            if (j != 1 && j != 5 && j != 7 && j != 11) assert(l.bias[j] == 0);
        }
        assert(l.bias[1] == -l.bias[5] && l.bias[7] == -l.bias[11]);
        if (k < 20 || k >= 450) off(l);
        if (k == 20) assert(l.phase == 1 && l.bias[1] > 0);
        if (l.phase) {
            assert(l.phase >= greatest);
            greatest = l.phase;
            if (std::abs(l.bias[6*foot+1]) > .001f) changed[l.phase] = true;
        }
        prev = l;
    }
    assert(greatest == 3 && changed[1] && changed[2] && changed[3]);
}

static void independent_landing_solution() {
    // Solve the full two-variable least squares problem independently on a
    // constant stance. Check the unsaturated part, not just roll limits.
    constexpr const char* part[] = {"hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"};
    std::array<std::string, 29> names{};
    for (int i = 0; i < 12; ++i)
        names[i] = std::string(i < 6 ? "left_" : "right_") + part[i % 6] + "_joint";
    auto est = supermimic::G1Odometry(names).estimate(pose(0, 0));
    assert(est.valid && est.clearance > .036);
    const double a = std::exp(.28 * std::sqrt(9.81/est.height)), b = a-1;
    const double h11 = b*b*(1+a*a)+18, h12 = a*b*b, h22 = b*b+18;
    Preview controller;
    double before = 0;
    int interior = 0;
    for (int k = 0; k < 130; ++k) {
        auto o = controller.step(pose(0, k), k == 20 ? 0 : -1, true);
        if (k < 20) continue;
        const double e = o.prediction - std::clamp<double>(o.prediction, -.035, .035);
        const double rhs1 = a*b*e*(1+a*a), rhs2 = a*a*b*e;
        const double u = (h22*rhs1-h12*rhs2)/(h11*h22-h12*h12);
        const double angle = std::clamp(.18*u/est.height, -.009, .009);
        const double expected = std::clamp(angle, before-.00064, before+.00064);
        assert(std::abs(o.bias[1]-expected) < 1e-7);
        if (expected == angle && std::abs(angle) < .009 && std::abs(angle) > .001) ++interior;
        before = expected;
    }
    assert(interior > 5);
}

int main() {
    independent_landing_solution();
    Preview model, mirror;
    mirrored_sequence(model, mirror);
    model.reset();
    mirror.reset();
    mirrored_sequence(model, mirror);

    model.reset();
    for (int i = 0; i < 20; ++i) off(model.step(pose(0, i), -1, true));
    auto active = model.step(pose(0, 20), 0, true);
    assert(active.phase && active.bias[1] > 0);
    for (int i = 0; i < 100; ++i) {
        auto duplicate = model.step(pose(0, 20), 1, true);
        assert(active.bias == duplicate.bias && active.phase == duplicate.phase);
    }
    off(model.step(pose(0, 20), -1, false));
    off(model.step(pose(0, 21), -1, true));
    off(model.step(pose(0, 22), 0, false));
    off(model.step(pose(0, 23), -1, true));
    // Rapid changes in the inferred support are rejected. No credible switch
    // means the controller must fade out without an additional event.
    assert(model.step(pose(0, 24), 0, true).phase == 1);
    for (int i = 25; i < 310; ++i) {
        const auto o = model.step(pose(i%2, i), -1, true);
        assert(o.phase <= 1);
        if (i >= 285) off(o);
    }

    model.reset();
    for (int i = 0; i < 20; ++i) off(model.step(pose(0, i), -1, true));
    auto spike = [](int i) {
        State s = pose(0, i);
        s.dq[6] = 20;
        return s;
    };
    for (int i = 20; i < 28; ++i) {
        auto o = model.step(spike(i), i == 20 ? 0 : -1, true);
        assert(o.phase == 1 && !o.bias[1]);
    }
    assert(model.step(pose(0, 28), -1, true).bias[1] > 0);
    for (int i = 29; i < 37; ++i) assert(model.step(spike(i), -1, true).phase == 1);
    off(model.step(spike(37), -1, true));
    off(model.step(pose(0, 38), -1, true));
    assert(model.step(pose(0, 39), 0, true).phase);
    off(model.step(pose(0, 51), 0, true));
    off(model.step(pose(0, 52), -1, true));
    assert(model.step(pose(0, 53), 0, true).phase);
    off(model.step(pose(0, 1), 0, true));
    for (int i = 2; i < 20; ++i) off(model.step(pose(0, i), -1, true));
    assert(model.step(pose(0, 20), 0, true).phase);
    State invalid = pose(0, 21);
    invalid.q[10] = std::numeric_limits<float>::quiet_NaN();
    off(model.step(invalid, 0, true));
    invalid = pose(0, 22);
    invalid.projected_gravity = {0, .8f, -.6f};
    off(model.step(invalid, 0, true));
}
