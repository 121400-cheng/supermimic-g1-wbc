#pragma once
// SIL metadata only. Timestamps are nanoseconds in a shared monotonic domain.
// A single receiver owns this object, polls even with no arrivals, and never
// refreshes an action's source time from its faster packet/transport sequence.
#include <cstdint>
#include <stdexcept>
namespace cadence {
using Time = std::uint64_t;
inline constexpr Time ms = 1'000'000, max_age = 60 * ms;

struct Stamp {
    Time packet, policy, source, sent;
};

enum class Verdict { idle, accept, hold, reject, damp };

class Watch {
    Time trip_, last_time_{};
    Stamp held_{};
    const char* reason_{};

    Verdict latch(const char* reason) noexcept {
        reason_ = reason;
        return Verdict::damp;
    }
public:
    explicit Watch(Time reserve = 2 * ms) : trip_(max_age - reserve) {
        if (reserve >= max_age) throw std::invalid_argument("Invalid watchdog reserve");
    }

    const char* reason() const noexcept { return reason_ ? reason_ : "none"; }

    Verdict update(Time now, const Stamp* fresh = nullptr) noexcept {
        if (reason_) return Verdict::damp;
        if (now < last_time_) return latch("receiver_clock");
        last_time_ = now;
        // An expired interval cannot be hidden by a fresh arrival at the same instant.
        if (held_.packet && now - held_.source >= trip_) return latch("expired_hold");
        if (!fresh) return held_.packet ? Verdict::hold : Verdict::idle;
        const Stamp p = *fresh;
        if (!p.packet || !p.policy) return latch("zero_id");
        if (p.packet <= held_.packet || p.policy < held_.policy) return Verdict::reject;
        if (p.sent > now || p.source > p.sent) return latch("invalid_time");
        if (p.policy == held_.policy && p.source != held_.source)
            return latch("restamped");
        if (p.sent < held_.sent || (p.policy > held_.policy && held_.packet && p.source <= held_.source))
            return latch("time_reversal");
        if (now-p.source >= trip_) return latch("stale_packet");
        held_ = p;
        return Verdict::accept;
    }
};
} // namespace cadence
