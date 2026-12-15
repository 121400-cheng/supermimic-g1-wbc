#pragma once
// Local, powered SIL stance change. No world pose, force, scheduled load,
// terrain, or truth contact signal enters this controller.
#include "g1_realtime_controller.hpp"
#include <algorithm>
#include <cmath>
namespace anchor {
using namespace supermimic;
struct Park {
    static constexpr int start=2500, steps=1250;
    int ready{}, progress{}, first=-1;
    float shift{},target{};
    static constexpr float ratio=.47f;
    template<class Support>
    void apply(G1LowCmd& cmd,const G1LowState& s,const Support& f,int t,float request) {
        float w2=0;
        for(float w:s.imu_ang_vel) w2+=w*w;
        // Filtered proxy for double support, not proof of contact.
        const bool gate=-s.projected_gravity[2]>.98f && w2<.16f &&
            f.weight>.10f && f.weight<.90f && f.confidence>.98f &&
            std::hypot(f.vx,f.vy)<.12f;
        ready=gate ? std::min(ready+1,50) : 0;
        if(first<0 && t>=start && ready==50 && request!=0){
            // Leave margin at both knees and ankles in the direction of travel.
            const float extend=std::min(s.q[3],s.q[9])-.17f;
            const float fold=std::min(.4f,
                (std::min(s.q[4],s.q[10])+.83f)/(1.f-ratio));
            const float room=request>0 ? extend:fold;
            if(room<=0) return;
            target=std::clamp(request,-room,room);
            first=t;
        }
        if(first<0) return;
        if(progress<steps && ready==50) ++progress;
        const float u=float(progress)/steps;
        shift=target*(u*u*u)*(10+u*(-15+6*u));
        for(int i:{0,6}) {
            cmd.q_des[i]+=ratio*shift;
            cmd.q_des[i+3]-=shift;
            cmd.q_des[i+4]+=(1.f-ratio)*shift;
        }
    }
};
}
