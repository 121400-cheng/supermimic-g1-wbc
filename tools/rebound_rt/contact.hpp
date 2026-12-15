#pragma once
// Frozen, stateless foot-state observer. The same 999-float observation drives the policy.
// A contact score is a model output, not a force measurement. Pit was absent in training.
#include <algorithm>
#include <array>
#include <cmath>
#include "contact_weights.hpp"

namespace rebound {
struct Contact {
    float air{}, support{}, wall{}, pit{}, release{};
};
inline constexpr float wall_threshold = .65f;

namespace observer {
inline std::array<float, 56> features(const std::array<float, 999>& x, int foot) noexcept {
    std::array<float, 56> f{};
    for (int i = 0; i < 2; ++i) {
        const int offset = foot*6 - i*29;
        for (int j = 0; j < 6; ++j) {
            const float sign = foot && (j == 1 || j == 2 || j == 5) ? -1.f : 1.f;
            const float q = sign*x[321+offset+j], v = sign*x[611+offset+j];
            f[24*i+j] = q;
            f[24*i+6+j] = v;
            f[24*i+12+j] = sign*x[901+offset+j]*weights::scale[j] - q;
            f[24*i+18+j] = v-sign*x[582+offset+j];
        }
    }
    const float side = foot ? -1.f : 1.f;
    f[48] = x[27];
    f[49] = side*x[28];
    f[50] = side*x[57];
    f[51] = x[58];
    f[52] = side*x[59];
    if (x[997] < x[998]) {
        f[53] = 1.f;
        f[54] = x[997];
        f[55] = x[998];
    }
    for (int i = 0; i < 56; ++i)
        f[i] = std::clamp((f[i]-weights::mean[i])*weights::inv[i], -5.f, 5.f);
    return f;
}

template<std::size_t Outputs, std::size_t Inputs>
inline auto dense(int m, const std::array<float, Inputs>& input,
                  const float (&w)[weights::members*Inputs*Outputs],
                  const float (&b)[weights::members*Outputs]) noexcept {
    std::array<float, Outputs> y{};
    for (std::size_t j = 0; j < Outputs; ++j) {
        const auto unit = m*Outputs+j;
        float x = b[unit];
        for (std::size_t i = 0; i < Inputs; ++i) x += input[i]*w[unit*Inputs+i];
        y[j] = Outputs == 4 ? x : std::max(x, 0.f);
    }
    return y;
}
} // namespace observer

inline std::array<Contact, 2> classify(const std::array<float, 999>& obs) noexcept {
    using namespace weights;
    std::array<Contact, 2> feet{};
    for (int k = 0; k < 2; ++k) {
        const auto f = observer::features(obs, k);
        auto& c = feet[k];
        for (int m = 0; m < members; ++m) {
            const auto h = observer::dense<32>(m, f, weight0, bias0);
            const auto z = observer::dense<16>(m, h, weight1, bias1);
            auto y = observer::dense<4>(m, z, weight2, bias2);
            const float best = *std::max_element(y.begin(), y.end());
            float sum = 0.f;
            for (float& p : y) sum += p = std::exp(p-best);
            const float scale_factor = 1.f/(sum*members);
            c.air += y[0]*scale_factor;
            c.support += y[1]*scale_factor;
            c.wall += y[2]*scale_factor;
            c.release += y[3]*scale_factor;
        }
    }
    return feet;
}
} // namespace rebound
