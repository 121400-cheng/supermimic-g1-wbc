#pragma once

// Second-stage wall score. Only causal Fast scores, no contact flags, clocks or route IDs.
// Feed both feet every 2 ms. Raw-score release and the refractory period remain upstream.
#include "calibrated_weights.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace cadence {

class Calibrated {
    using Pair = std::array<float, 2>;
    std::array<Pair, 51> ring_{};
    std::size_t head_{};

    float score(int side) const noexcept {
        const auto past = [this](std::size_t lag, int foot) {
            return static_cast<double>(ring_[(head_ + ring_.size() - lag) % ring_.size()][foot]);
        };
        const double p = past(0, side);
        const double q = std::clamp(p, 1.e-5, 1.-1.e-5);
        double z = calibration::weights[0];
        std::size_t j = 1;
        auto add = [&](double value) { z += calibration::weights[j++] * value; };
        add(p);
        add(std::log(q/(1.-q)));
        add(past(0, 1-side));
        add(past(1, side));
        int start = 1;
        for (int end : {3, 10, 24, 50}) {
            double sum = 0., peak = 0., other = 0.;
            for (int k = start; k <= end; ++k) {
                const double v = past(k, side);
                sum += v;
                peak = std::max(peak, v);
                other = std::max(other, past(k, 1-side));
            }
            add(sum/(end-start+1));
            add(peak);
            add(other);
            start = end+1;
        }
        return static_cast<float>(1./(1.+std::exp(-z)));
    }

public:
    void reset() noexcept { ring_ = {}; head_ = 0; }

    Pair step(const Pair& raw) noexcept {
        for (float v : raw) if (!(v >= 0.f && v <= 1.f)) {
            reset();
            return {};
        }
        ring_[head_] = raw;
        const Pair out{score(0), score(1)};
        head_ = (head_ + 1) % ring_.size();
        return out;
    }
};
}  // namespace cadence
