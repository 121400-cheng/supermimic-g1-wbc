#pragma once

// Causal 500 Hz binary wall observer. Features and scaling follow tools/rebound_fast.py.
// The command input is the previous sent q_des in physical joint coordinates.
#include <algorithm>
#include <array>
#include <cmath>
#include "g1_realtime_controller.hpp"
#include "fast_weights.hpp"

namespace pivot {
class Fast {
    struct Sample {
        std::array<float, 12> v{};
        std::array<float, 3> w{};
    };
    std::array<Sample, 10> history_{};
    std::size_t head_{};
    bool ready_{};

    template<std::size_t Out, std::size_t In>
    static auto layer(int member, const std::array<float, In>& x,
                      const float (&w)[fast_weights::members * Out * In],
                      const float (&b)[fast_weights::members * Out]) noexcept {
        std::array<float, Out> y{};
        for (std::size_t j = 0; j < Out; ++j) {
            const std::size_t row = member * Out + j;
            float z = b[row];
            for (std::size_t i = 0; i < In; ++i) z += x[i] * w[row * In + i];
            const float sigmoid = 1.f / (1.f + std::exp(-z));
            y[j] = Out == 1 ? sigmoid : z * sigmoid;
        }
        return y;
    }

    float score(int side, const supermimic::G1LowState& s, const std::array<float, 29>& target) const noexcept {
        using namespace fast_weights;
        static_assert(std::size(mean) == 60 && std::size(sigma) == 60);
        std::array<float, 60> x{};
        constexpr int lags[] = {1, 3, 6, 10};
        for (int j = 0; j < 6; ++j) {
            const int k = side * 6 + j;
            const float sign = side && (j == 1 || j == 2 || j == 5) ? -1.f : 1.f;
            x[j] = sign * s.q[k];
            x[6 + j] = sign * s.dq[k];
            x[12 + j] = sign * (target[k] - s.q[k]);
            for (int i = 0; i < 4; ++i) {
                const auto& prev = history_[(head_ + 10 - lags[i]) % 10];
                x[24 + i * 9 + j] = sign * (s.dq[k] - prev.v[k]);
            }
        }
        for (int j = 0; j < 3; ++j) {
            const float sign = side && j != 1 ? -1.f : 1.f;
            x[18 + j] = sign * s.imu_ang_vel[j];
            x[21 + j] = (side && j == 1 ? -1.f : 1.f) * s.projected_gravity[j];
            for (int i = 0; i < 4; ++i) {
                const auto& prev = history_[(head_ + 10 - lags[i]) % 10];
                x[30 + i * 9 + j] = sign * (s.imu_ang_vel[j] - prev.w[j]);
            }
        }
        for (std::size_t j = 0; j < x.size(); ++j)
            x[j] = std::clamp((x[j] - mean[j]) / sigma[j], -6.f, 6.f);
        float sum = 0;
        for (int m = 0; m < members; ++m) {
            const auto h = layer<48>(m, x, weight0, bias0);
            const auto z = layer<24>(m, h, weight1, bias1);
            sum += layer<1>(m, z, weight2, bias2)[0];
        }
        return sum / members;
    }

public:
    void reset() noexcept { ready_ = false; head_ = 0; }

    std::array<float, 2> step(const supermimic::G1LowState& s,
                              const std::array<float, 29>& previous_q_des) noexcept {
        // Invalid data suppresses both outputs. Fault handling belongs to the parent controller.
        for (int i = 0; i < 12; ++i) {
            if (!std::isfinite(s.q[i]) || !std::isfinite(s.dq[i]) || !std::isfinite(previous_q_des[i])) {
                reset();
                return {};
            }
        }
        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(s.projected_gravity[i]) || !std::isfinite(s.imu_ang_vel[i])) {
                reset();
                return {};
            }
        }
        Sample current{};
        std::copy_n(s.dq.begin(), 12, current.v.begin());
        current.w = s.imu_ang_vel;
        if (!ready_) {
            // Clamp unavailable lags to the first packet exactly as in the training code.
            history_.fill(current);
            ready_ = true;
            return {};
        }
        const std::array<float, 2> y{score(0, s, previous_q_des), score(1, s, previous_q_des)};
        history_[head_] = current;
        head_ = (head_ + 1) % history_.size();
        return y;
    }
};
} // namespace pivot
