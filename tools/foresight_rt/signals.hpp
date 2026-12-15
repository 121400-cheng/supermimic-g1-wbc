#pragma once
#include "g1_realtime_controller.hpp"
#include <array>
#include <algorithm>
#include <cstdint>

namespace foresight {
// Causal packet before any overlay. No simulator contact, pose or future packet data.
using Signals = std::array<float,116>;
inline Signals signals(const supermimic::G1LowState& s,
                       const std::array<float,29>& target,
                       const std::array<float,999>& packet, uint64_t now, uint64_t source,
                       bool enabled, std::array<float,2> scores) {
    Signals a{};
    std::copy_n(s.q.begin(),12,a.begin());
    std::copy_n(s.dq.begin(),12,a.begin()+12);
    std::copy_n(target.begin(),12,a.begin()+24);
    std::copy_n(s.imu_ang_vel.begin(),3,a.begin()+36);
    std::copy_n(s.projected_gravity.begin(),3,a.begin()+39);
    std::copy_n(packet.begin()+930,69,a.begin()+42);
    a[111]=now>=s.timestamp_us ? (now-s.timestamp_us)*.001f : -1.f;
    a[112]=enabled && s.projected_gravity[2]<-.64f && packet[930]>.34f && packet[930]<1.18f;
    a[113]=scores[0]; a[114]=scores[1];
    a[115]=now>=source ? (now-source)*.001f : -1.f;
    return a;
}
} // namespace foresight
