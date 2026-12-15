#pragma once
// SIL probe only. One owner in the simulated drive domain. Transport tasks may
// stop submitting packets; they never cancel the independent watchdog tick.
#include "../cadence_watch/watch.hpp"

namespace foresight::watch {
using cadence::Stamp;
using cadence::Time;
using cadence::Verdict;
using cadence::ms;
constexpr Time epoch = 1'000 * ms; // local anchor; leaves room for negative remote offset
constexpr Time validity = 8'000 * ms;
constexpr Time residual = 250'000; // assumed error of offset estimate at anchor
constexpr Time drift_ppm = 100;
constexpr Time uncertainty = residual + (validity / 1'000'000) * drift_ppm;
constexpr Time reserve = 2 * ms;

// Fixed conservative translation for the entire anchor validity interval.
// Never re-date a held sample when its PD packet is reissued. A new epoch
// requires constructing a new Watch after disarming, never an implicit reset.
class Drive {
    cadence::Watch watch_{reserve};
    std::int64_t adjustment_;
    const char* fault_{};
    Verdict latch(const char* why) noexcept {
        fault_ = why;
        return Verdict::damp;
    }
public:
    explicit Drive(std::int64_t estimated_offset_ns, Time bound = uncertainty) {
        if (estimated_offset_ns < -100'000'000 || estimated_offset_ns > 100'000'000 ||
            bound >= cadence::max_age - reserve)
            throw std::invalid_argument("Invalid clock contract");
        adjustment_ = estimated_offset_ns + static_cast<std::int64_t>(bound);
    }
    const char* reason() const noexcept { return fault_ ? fault_ : watch_.reason(); }
    Verdict poll(Time local, const Stamp* packet = nullptr) noexcept {
        if (fault_) return Verdict::damp;
        if (local < epoch || local >= epoch + validity) return latch("sync_expired");
        Stamp translated{};
        if (packet) {
            translated = *packet;
            // Restrict the timestamp domain before signed conversion.
            if (packet->source < epoch / 2 || packet->sent > epoch + validity + epoch / 2 ||
                packet->source > packet->sent) return latch("stamp_range");
            translated.source = static_cast<std::int64_t>(packet->source) - adjustment_;
            translated.sent = static_cast<std::int64_t>(packet->sent) - adjustment_;
        }
        const auto v = watch_.update(local, packet ? &translated : nullptr);
        return v == Verdict::damp ? latch(watch_.reason()) : v;
    }
};
} // namespace foresight::watch
