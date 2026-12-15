#pragma once
// Optional post-policy correction, using only the exact deployed packet.
// No contact force, global position, physics flags or terrain map enters this class.
#include "contact.hpp"
#include "g1_odometry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace rebound {
using Config = supermimic::G1RealtimeController::Config;
using Packet = std::array<float, 999>;
using Action = std::array<float, 29>;
struct Intervention {
    std::array<float,2> wall{}, support{}, release{}, pit{};
    float unload{}, balance{}, peak{}, margin{};
};

class Recovery {
    using Odom = supermimic::G1Odometry;
    Config cfg_;
    bool unload_, balance_;
    int near_{}, remaining_{}, foot_{};
    float pulse_{};
    Odom odom_;
    static auto joints() {
        std::array<std::string,29> names{};
        constexpr const char* parts[] = {"hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll"};
        for (int j=0; j<12; ++j)
            names[j] = std::string(j<6 ? "left_" : "right_")+parts[j%6]+"_joint";
        return names;
    }

    // Limit every axis against the nominal requested effort at two endpoints.
    // If the policy already exceeds the reserve, allow relief but no increase.
    float project(const Packet& x, const Action& a, int j, float delta) const noexcept {
        const float k = cfg_.kp[j], scale = cfg_.action_scale[j];
        const float v = x[611+j], q = x[321+j];
        const float target = a[j]*scale;
        const float slew = std::max(.14f,std::abs(target-x[901+j]*scale));
        const float step = target-x[901+j]*scale;
        float low = std::max(-.065f,-slew-step), high = std::min(.065f,slew-step);
        for (const float dt : {0.f,.020f}) {
            const float pd = k*(target-q-dt*v)-cfg_.kd[j]*v;
            const float budget = std::max(.90f*cfg_.torque_limit[j],std::abs(pd));
            low = std::max(low,(-budget-pd)/k);
            high = std::min(high,(budget-pd)/k);
        }
        return std::clamp(delta,low,high);
    }

public:
    Recovery(const std::string& mode, const Config& config) :
        cfg_(config), unload_(mode=="unload"||mode=="rebound"),
        balance_(mode=="balance"||mode=="rebound"), odom_(joints()) {
        if (!unload_ && !balance_ && mode!="relay") throw std::invalid_argument("Unknown recovery arm");
        for (int j=0; j<12; ++j)
            if (!(cfg_.kp[j]>0 && cfg_.action_scale[j]>0 && cfg_.torque_limit[j]>0))
                throw std::invalid_argument("Missing leg calibration");
    }
    void reset() noexcept { near_=remaining_=foot_=0; pulse_=0; }
    Intervention apply(const Packet& x, Action& a) noexcept { return respond(x,a,classify(x)); }

    // Public to allow deterministic single-fault injection in a native unit test.
    Intervention respond(const Packet& x, Action& a, const std::array<Contact,2>& feet) noexcept {
        Intervention out{};
        for (int i=0; i<2; ++i) {
            out.wall[i]=feet[i].wall; out.support[i]=feet[i].support;
            out.pit[i]=feet[i].pit; out.release[i]=feet[i].release;
        }
        if (!(unload_ || balance_)) return out;
        if (!(x[930]>.34f && x[930]<1.18f) || x[29]>-.64f) { reset(); return out; }
        // The lip can have just left the rear of the scanner during an impact.
        if (x[997]<x[998] && x[997]<.40f && x[998]>-.34f) near_=12;
        else if (near_>0) --near_;
        if (!near_) { reset(); return out; }
        const int hit=feet[1].wall>feet[0].wall;
        if (feet[hit].wall>=wall_threshold && feet[hit].wall-feet[1-hit].wall>.15f) {
            remaining_=8;
            foot_=hit;
            pulse_=std::clamp(.55f+(feet[hit].wall-wall_threshold),.55f,1.f);
        }
        if (!remaining_) return out;
        const int j=6*foot_, other=6-j;
        const float decay=remaining_/8.f;
        --remaining_;
        Action relief{}, shift{};
        if (unload_ && decay>.5f && feet[foot_].support<.65f && feet[foot_].release<.6f) {
            // Shorten the striking leg. Relax the instantaneous demand toward
            // the present joint position, then bias knee flexion and toe clearance.
            const float blend=pulse_*(2*decay-1);
            for (int axis : {j,j+3,j+4}) {
                const float relax=std::clamp(.10f*(x[321+axis]-a[axis]*cfg_.action_scale[axis]),-.023f,.023f);
                const float flex=axis==j+3 ? .050f : axis==j ? -.012f : -.030f;
                relief[axis]=blend*(relax+flex);
            }
        }
        if (balance_ && feet[1-foot_].support>=.45f && feet[1-foot_].wall<.25f) {
            supermimic::G1LowState s{};
            for (int k=0; k<3; ++k) {
                s.projected_gravity[k]=x[27+k]; s.imu_ang_vel[k]=x[57+k];
            }
            for (int k=0; k<12; ++k) {
                s.q[k]=x[321+k]+cfg_.default_q[k]; s.dq[k]=x[611+k];
            }
            const auto estimate=odom_.estimate(s);
            if (estimate.valid) {
                const auto p=odom_.contact_positions(s)[1-foot_];
                // Linear inverted-pendulum approximation. Pelvis represents COM;
                // extrapolate its velocity relative to the estimated support centre.
                const double t=std::sqrt(estimate.height/9.81);
                const double dx=t*estimate.vx-p.x, dy=t*estimate.vy-p.y;
                out.margin=static_cast<float>(std::min(.095-std::abs(dx),.045-std::abs(dy)));
                const float pitch=x[27]+.09f*x[58], roll=-x[28]+.09f*x[57];
                const float f=static_cast<float>(std::clamp(dx-.095,-.12,.20));
                const float l=static_cast<float>(std::clamp(dy,-.15,.15));
                const float drive=decay*std::clamp(-out.margin/.12f,0.f,1.f);
                const float forward=drive*std::clamp(.085f*f+.055f*pitch,-.022f,.022f);
                const float side=drive*std::clamp(.12f*l-.05f*roll,-.021f,.021f);
                // Redistribute the next step and oppose trunk rotation at the supporting ankle.
                shift[j]=-forward; shift[j+4]=forward;
                shift[j+1]=side; shift[j+5]=-side;
                shift[other+4]=drive*std::clamp(-.08f*pitch,-.020f,.020f);
                shift[other+5]=drive*std::clamp(-.08f*roll,-.020f,.020f);
            }
        }
        for (int k=0; k<12; ++k) {
            const float first=project(x,a,k,relief[k]);
            const float combined=project(x,a,k,relief[k]+shift[k]);
            out.unload=std::max(out.unload,std::abs(first));
            out.balance=std::max(out.balance,std::abs(combined-first));
            out.peak=std::max(out.peak,std::abs(combined));
            if (combined!=0) a[k]+=combined/cfg_.action_scale[k];
        }
        return out;
    }
};
} // namespace rebound
