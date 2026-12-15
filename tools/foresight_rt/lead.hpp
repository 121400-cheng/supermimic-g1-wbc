#pragma once

#include "g1_realtime_controller.hpp"
#include "residual_weights.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace foresight {

// Capture contract: q, dq, raw policy q_des, IMU, policy observation tail,
// sensor age, permission, both observer scores and current policy age.
using LeadInput = std::array<float,116>;
struct Offsets {
    std::array<float,12> lead{}, residual{};
};

class Lead {
    static constexpr int axes[3]{0,3,4};
    std::array<std::array<float,12>,10> target_{};
    std::array<float,12> previous_{};
    unsigned head_{}, count_{};
    int foot_{-1}, life_{};
public:
    void reset() noexcept { *this = Lead{}; }

    // Forecast displacement error relative to q + 16 ms * dq. No measured
    // torque, future packets, wall labels, course ID or simulation state.
    static std::array<double,3> predict16(const LeadInput& x, int side) noexcept {
        std::array<double,3> y{};
        if (side < 0 || side > 1) return y;
        std::array<double,6> f{};
        for (int a=0;a<3;++a) {
            const int j=6*side+axes[a];
            f[a] = std::clamp((double(x[24+j])-x[j])*2.,-2.,2.);
            f[3+a] = std::clamp(double(x[12+j])*.125,-2.,2.);
        }
        for (int a=0;a<3;++a) {
            const auto& w = correction::weights[a];
            double z=0.;
            for (int i=0;i<6;++i) z += f[i]*w[i];
            const double e=f[a], v=f[3+a];
            z += e*std::abs(e)*w[6] + v*std::abs(v)*w[7] + e*std::abs(v)*w[8];
            y[a] = std::clamp(z,-.09,.09);
        }
        return y;
    }

    // One call per 2 ms physics step. Returned terms are separate. The parent
    // owns final summation with any other correction and torque projection.
    Offsets step(const LeadInput& x, const supermimic::G1RealtimeController::Config& cfg,
                 float actuator_ms, int event_foot, bool residual) noexcept {
        Offsets out;
        const float sensor=x[111], age=x[115], h=sensor+actuator_ms;
        if (!(x[112]==1.f && sensor>=0.f && sensor<=20.f && actuator_ms>=0.f &&
              actuator_ms<=20.f && h>0.f && h<=32.f && age>=0.f && age+actuator_ms<60.f)
            || event_foot < -1 || event_foot > 1) {
            reset();
            return out;
        }
        for (int j=0;j<12;++j) {
            if (!(std::isfinite(x[j]) && std::isfinite(x[12+j]) && std::isfinite(x[24+j]) &&
                  cfg.kp[j]>0 && std::isfinite(cfg.kp[j]) && cfg.kd[j]>=0 && std::isfinite(cfg.kd[j]) &&
                  cfg.torque_limit[j]>0 && std::isfinite(cfg.torque_limit[j]))) {
                reset();
                return {};
            }
        }
        // Residual fit is local to a 16 ms forecast. Suppress extrapolation
        // far outside that range, and never retain an event across modes.
        if (!residual || h<12.f || h>20.f) { foot_=-1; life_=0; }
        else if (event_foot>=0) { foot_=event_foot; life_=36; }
        const auto model=predict16(x,foot_);
        const float fraction=life_ ? std::min({1.f,(37-life_)/4.f,life_/24.f}) : 0.f;
        for (int side=0;side<2;++side) for (int a=0;a<3;++a) {
            const int j=6*side+axes[a];
            const float v=x[12+j], err=x[24+j]-x[j];
            const float tau=cfg.kp[j]*err-cfg.kd[j]*v;
            // Leave a reserve both at the measured state and under a
            // constant-speed receipt estimate. The actual receiver can differ.
            const float predicted=tau-cfg.kp[j]*.001f*h*v;
            const float load=std::max(std::abs(tau),std::abs(predicted))/cfg.torque_limit[j];
            const float reserve=std::clamp((.85f-load)*4.f,0.f,1.f);
            const float weight=std::min(reserve,std::clamp((.90f-load)*cfg.torque_limit[j]/
                                                            (.009f*cfg.kp[j]),0.f,1.f));
            // Difference over one policy period, not one servo tick. Avoid
            // chasing action jumps when joint and target travel in opposition.
            const float slope=count_>=10 ? 50.f*(x[24+j]-target_[head_][j]) : 0.f;
            const float aligned=slope*v>0 ? std::clamp((std::abs(v)-.4f)/1.6f,0.f,1.f) : 0.f;
            const float raw=.001f*aligned*(.08f*actuator_ms*std::clamp(slope,-8.f,8.f)
                                           +.035f*h*std::clamp(v,-8.f,8.f));
            const float wanted=std::clamp(raw,-.006f,.006f);
            previous_[j]=std::clamp(wanted,previous_[j]-.0015f,previous_[j]+.0015f);
            out.lead[j]=weight*previous_[j];
            if (side==foot_) {
                const float delta=static_cast<float>(model[a])*(h/16.f)*(h/16.f);
                out.residual[j]=weight*fraction*std::clamp(.035f*delta,-.003f,.003f);
            }
        }
        if (life_ && --life_==0) foot_=-1;
        std::copy_n(x.begin()+24,12,target_[head_].begin());
        head_=(head_+1)%10;
        count_=std::min(10u,count_+1);
        return out;
    }
};
} // namespace foresight
