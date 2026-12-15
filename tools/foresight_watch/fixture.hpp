#pragma once
// Test-only insertion at the command/plant boundary of the frozen Cadence simulator.
#include "drive.hpp"
#include <cstdlib>
#include <string>

namespace foresight::watch {
class Fixture {
    using Packet = supermimic::CommandTransport::Packet;
    static constexpr int start = 800; // pre-integration 1600 ms
    static constexpr int duration = 27;
    Drive watch_{8'000'000};
    Packet held_{};
    bool armed_{}, independent_{}, stopped_{};
    int trip_{-1};
    // The sender is 8.25 ms ahead at synchronization, and runs 100 ppm fast.
    static Time remote(Time elapsed_us) noexcept {
        return epoch + elapsed_us * 1000 + 8'250'000 + elapsed_us / 10;
    }
public:
    Fixture() {
        const char* mode = std::getenv("FORESIGHT_GUARD");
        if (!mode || (std::string(mode)!="receiver" && std::string(mode)!="drive"))
            throw std::invalid_argument("Set FORESIGHT_GUARD");
        independent_ = std::string(mode)=="drive";
    }
    const Packet& apply(int k, const Packet& rx, float kd) {
        if (stopped_) return held_;
        if (rx.cmd.estop_active) throw std::runtime_error("Unexpected prior local stop");
        const bool blocked = k >= start && k < start + duration;
        if (blocked && !independent_) return held_;
        if (!rx.cmd.policy_seq && !armed_ && !blocked) return held_ = rx;
        const Stamp incoming{rx.seq,rx.cmd.policy_seq,remote(rx.source_us),remote(rx.sent_us)};
        const auto v = watch_.poll(epoch + k*2*ms, blocked ? nullptr : &incoming);
        if (v == Verdict::accept) {
            armed_=true;
            held_=rx;
        } else if (v == Verdict::damp) {
            if (!armed_ || std::string(watch_.reason()) != "expired_hold")
                throw std::runtime_error(watch_.reason());
            trip_=k;
            stopped_=true;
            auto& cmd=held_.cmd;
            cmd.estop_active=true;
            cmd.kp.fill(0);
            cmd.kd.fill(kd);
            cmd.dq_des.fill(0);
            cmd.tau_ff.fill(0);
            cmd.tau_total.fill(0);
        } else if (!blocked || v!=Verdict::hold) {
            throw std::runtime_error("Unexpected fixture transition");
        }
        return held_;
    }
    bool done(int k) const noexcept {
        return trip_ >= 0 && k+1 >= trip_+400; // continue physics 800 ms, even after a fall
    }
};
} // namespace foresight::watch
