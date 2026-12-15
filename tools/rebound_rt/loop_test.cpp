// Synthetic 999-input ONNX actors emit previous_action + q_relative + bias.
// No production assets, MuJoCo plant or device required.
#include "loop.hpp"
#include <cassert>
#include <limits>

int main() {
    using namespace supermimic;
    OnnxPolicyRunner primary("primary.onnx", 1);
    G1RealtimeController::Config cfg;
    cfg.action_scale.fill(.25f);
    cfg.kp.fill(50.f);
    cfg.kd.fill(2.f);
    cfg.torque_limit.fill(60.f);
    G1LowState s{};
    const Command4D cmd{};
    std::array<float,kHeightScanDim> scan{};
    const auto step = [&](auto& ctrl, int tick, int latency = 0) {
        const auto now = 2000ULL*tick;
        s.timestamp_us = 2000ULL*std::max(0,tick-latency);
        return ctrl.step_sim_500hz(s, cmd, &scan, now, now);
    };
    {
        G1RealtimeController standard(primary, cfg);
        rebound::Controller wrapper(primary,cfg,"relay","","","");
        standard.reset(s);
        wrapper.reset(s);
        for (int k = 0; k < 200; ++k) {
            s.q[0] = .001f*k;
            s.dq[0] = -2.f*k;
            const auto a = step(standard,k,4), b = step(wrapper,k,4);
            assert(!a.estop_active && !b.estop_active && a.policy_seq == b.policy_seq);
            assert(a.q_des == b.q_des && a.tau_total == b.tau_total && a.kp == b.kp && a.kd == b.kd);
            assert(wrapper.last_action() == standard.last_action());
            assert(wrapper.action_source_us() == standard.action_source_us());
        }
        s.q[1] = std::numeric_limits<float>::quiet_NaN();
        assert(step(wrapper,200).estop_active);
        s = {};
        assert(step(wrapper,201).estop_active);
        s = {};
        wrapper.reset(s);
        assert(!step(wrapper,0).estop_active);
        assert(wrapper.last_action()[0] == 1.f);
    }
    {
        // Sensor is already 8 ms old. 12 ms service is just admissible,
        // 12 ms + 1 ns is not, even when the worker finishes before 20 ms.
        std::ofstream("ages.txt") << "4000000 4000000\n12000000 4000000\n12000001 4000000\n"
                                  "4000000 4000000\n4000000 100000000\n4000000 4000000\n";
        rebound::Controller c(primary,cfg,"relay","ages.txt","fallback.onnx","ages.csv");
        s = {};
        c.reset(s);
        for (int k = 0; k < 60; ++k) {
            const auto out = step(c,k,4);
            if (k >= 56) {
                assert(out.estop_active && !out.policy_seq && out.kp[0] == 0 && out.kd[0] == cfg.kd_estop);
                continue;
            }
            assert(!out.estop_active);
            const unsigned expected = k < 2 ? 0 : k < 16 ? 1 : k < 32 ? 2 : 4;
            assert(out.policy_seq == expected);
            assert(c.action_source_us() == (expected == 4 ? 52000 : expected == 2 ? 12000 : 0));
            assert(c.last_action()[0] == (expected == 4 ? 12.f : static_cast<float>(expected)));
            assert(out.q_des[0] == .25f*c.last_action()[0]);
        }
        assert(c.policy_ticks() == 5);
        c.stop_policy_thread();
        s = {};
        c.reset(s);
        for (int k = 0; k <= 2; ++k) assert(!step(c,k).estop_active);
        assert(c.last_action()[0] == 1.f && c.policy_ticks() == 1);
    }
    {
        // A job for the third slot defers until 52 ms. Its observation
        // must still be the one sampled at 40 ms, including the held action.
        std::ofstream("busy.txt") << "2000000 2000000\n31000000 2000000\n50000000 2000000\n";
        rebound::Controller c(primary,cfg,"relay","busy.txt","fallback.onnx","busy.csv");
        s = {};
        c.reset(s);
        for (int k = 0; k < 30; ++k) {
            s.q[0] = k == 20 ? 3.f : 0.f;
            const auto out = step(c,k);
            assert(!out.estop_active);
            assert(out.policy_seq == (k == 0 ? 0 : k < 27 ? 1 : 3));
        }
        assert(c.action_source_us() == 40000 && c.last_action()[0] == 14.f);
        bool rejected = false;
        try { step(c,30); } catch (const std::out_of_range&) { rejected = true; }
        assert(rejected);
    }
    for (const auto* bad : {"", "2000", "1 2 3", "-1 1000", "100 3.2", "2000 2000\n\n"}) {
        std::ofstream("bad.txt") << bad;
        bool rejected = false;
        try {
            rebound::Controller c(primary,cfg,"relay","bad.txt","fallback.onnx","");
        } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
}
