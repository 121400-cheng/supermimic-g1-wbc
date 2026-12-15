#pragma once
// Causal augmentation for the Span joint-impedance hold. No access to force,
// terrain, simulator position, or scheduled times.
#include "g1_realtime_controller.hpp"
#include <algorithm>
#include <cmath>

namespace tide {
using namespace supermimic;

struct Stabilizer {
    float fp{},fr{},pitch{},roll{};
    template<class Rest>
    void update(G1LowCmd& c,const G1LowState& s,const Rest& rest) {
        // Linearized stance inclination derived from pelvis gravity and the
        // average thigh/shank angles. Signed about local pitch and roll axes.
        float p=s.projected_gravity[0]-rest.gx;
        float r=rest.gy-s.projected_gravity[1];
        float dp=s.imu_ang_vel[1],dr=s.imu_ang_vel[0];
        for(int i:{0,6}){
            p+=.4f*(s.q[i]-rest.q[i])+.2f*(s.q[i+3]-rest.q[i+3]);
            r+=.4f*(s.q[i+1]-rest.q[i+1]);
            dp+=.4f*s.dq[i]+.2f*s.dq[i+3];
            dr+=.4f*s.dq[i+1];
        }
        fp+=.20f*(dp-fp);
        fr+=.20f*(dr-fr);
        // A quiet band reduces corrections induced by encoder and IMU noise.
        auto zone=[](float x,float dead){return x-std::clamp(x,-dead,dead);};
        const float u=125*zone(p,.008f)+39*zone(fp,.05f);
        const float v=110*zone(r,.008f)+32*zone(fr,.05f);
        pitch=std::clamp(pitch+std::clamp(u-pitch,-1.f,1.f),-11.f,11.f);
        roll=std::clamp(roll+std::clamp(v-roll,-.8f,.8f),-7.f,7.f);
        for(int i:{0,6}){
            c.q_des[i+4]+=pitch/c.kp[i+4];
            c.q_des[i+5]+=roll/c.kp[i+5];
        }
    }
};
} // namespace tide
