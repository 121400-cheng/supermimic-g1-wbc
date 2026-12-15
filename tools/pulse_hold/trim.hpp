#pragma once
#include "accord_hold/shift.hpp"

namespace pulse {
using namespace supermimic;
struct Trim:accord::Shift {
    float watts{},effort{},base_nm{},base_w{},offset{};
    int terminal{};
    template<class Config, class Support>
    bool rest(G1LowCmd& c,const G1LowState& s,const Config& cfg,int t,const Support& f){
        if(t<10300)return pact::Balance::rest(c,s,cfg,t,f);
        const bool quiet=boost<1e-5f && detector<.65f && f.weight>.25f &&
           f.weight<.75f && f.confidence>.98f && s.projected_gravity[2]<-.98f;
        sure=quiet?std::min(sure+1,100):0;
        if(t>=10500 && sure==100 && ramp<750){
            if(!ramp){
                base_nm=effort;base_w=watts;
                const float cap=study=="soft"?.25f:study=="medium"?.5f:.75f;
                target_x=std::clamp(.2f*load_x,-cap,cap);
                target_y=std::clamp(.08f*load_y,-.1f,.1f);
            }
            ++ramp;
            const float u=float(ramp)/750;
            const float w=u*u*u*(10+u*(-15+6*u));
            x=w*target_x; y=w*target_y;
        }
        const auto raw=bias;
        for(int i:{4,10}){bias[i]+=x;bias[i+1]+=y;}
        const bool ok=pact::Balance::rest(c,s,cfg,t,f);
        bias=raw;
        if(ok){
            auto tau=[&](int j){return c.kp[j]*(c.q_des[j]-s.q[j])-c.kd[j]*s.dq[j];};
            load_x+=.03f*(.5f*(tau(4)+tau(10))-load_x);
            load_y+=.03f*(.5f*(tau(5)+tau(11))-load_y);
            float w=0,e=0;
            for(int j=0;j<kNumJoints;++j){float v=tau(j);w+=std::abs(v*s.dq[j]);e+=v*v;}
            watts+=.03f*(w-watts);effort+=.03f*(e-effort);
        }
        return ok;
    }
};
}
