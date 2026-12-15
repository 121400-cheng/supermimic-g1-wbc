#pragma once
#include "g1_odometry.hpp"
#include <array>
#include <string>
#include <cmath>
#include <algorithm>

// SIL only. The sole proxy comes from encoders and the pelvis IMU.
// Neither physical contact labels nor a future sample enter the estimator.
namespace reach {
using namespace supermimic;
struct Support {
    G1Odometry odom;
    float vx=0,vy=0,weight=.5f,confidence=0,request=0,entry=0;
    float extra=0;
    int side=0;
    explicit Support(const std::array<std::string,kNumJoints>& names):odom(names){}
    void sample(const G1LowState& s){
        const auto f=odom.estimate(s);
        if(!f.valid){
            side=0;
            confidence*=.90f;
            weight+=.1f*(.5f-weight);
            return;
        }
        confidence+=.10f*(1-confidence);
        vx+=.06f*std::clamp(float(f.vx)-vx,-.9f,.9f);
        vy+=.06f*std::clamp(float(f.vy)-vy,-.9f,.9f);
        weight+=.16f*(float(f.left_weight)-weight);
        side=weight>.8f?1:(weight<.2f?-1:0);
    }
    template<class Rest>
    void brace(G1LowCmd& c,const G1LowState& s,const Rest& rest,float gain) {
        // Restoring roll rate by a symmetric hip roll bias and opposing
        // knee torques. Relieve the airborne knee as the sole gap grows.
        const float lean=s.projected_gravity[1]-rest.gy;
        const float dead=vy-std::clamp(vy,-.045f,.045f);
        const float response=confidence*(28*dead+45*lean);
        const float target=std::clamp(gain*response,-5.f,5.f);
        extra+=std::clamp(target-extra,-.5f,.5f);
        for(int i:{0,6}){
            const float w=i==0?weight:1-weight;
            c.q_des[i+1]+=.7f*extra*(.5f+w)/c.kp[i+1];
            c.q_des[i+3]+=(i==0?-1.f:1.f)*extra*(.4f+.6f*w)/c.kp[i+3];
        }
    }
    float stop(int t,float gain) {
        if(t==0) entry=std::clamp(vx*confidence*gain,0.f,.9f);
        const float phase=std::clamp(t/300.f,0.f,1.f);
        request=entry*(1.f-phase)*(1.f-phase)*(1.f+2*phase);
        return request;
    }
};
} // namespace reach
