#pragma once
#include "accord_hold/shift.hpp"

namespace pulse {
using namespace supermimic;
struct Trim:accord::Shift {
    float watts{},effort{},base_nm{},base_w{},offset{};
    int terminal{},advance{};
    float ceiling{};
    template<class Config, class Support>
    bool rest(G1LowCmd& c,const G1LowState& s,const Config& cfg,int t,const Support& f){
        if(study=="accord")return accord::Shift::rest(c,s,cfg,t,f);
        if(study!="pulse" && study!="prepare")return false;
        if(t<10300)return pact::Balance::rest(c,s,cfg,t,f);
        const bool quiet=boost<1e-5f && detector<.65f && f.weight>.25f &&
           f.weight<.75f && f.confidence>.98f && s.projected_gravity[2]<-.98f;
        sure=quiet?std::min(sure+1,100):0;
        if(t>=10500 && sure==100 && ramp<750){
            if(!ramp){
                base_nm=effort;base_w=watts;
                // Scale a bounded trim by excess squared demand over the 110 Nm^2
                // planning target. High power or existing lateral load reduces travel.
                const float excess=std::clamp((base_nm-110.f)/60.f,0.f,1.f);
                const float burden=1.f+.20f*base_w+.25f*std::abs(load_y);
                const float cap=.12f+.28f*excess/burden;
                ceiling=base_w+.20f;
                target_x=std::clamp(.2f*load_x,-cap,cap);
                target_y=std::clamp(.08f*load_y,-.1f,.1f);
            }
            ++ramp;
            const float u=float(ramp)/750;
            const float w=u*u*u*(10+u*(-15+6*u));
            x=w*target_x; y=w*target_y;
        }
        const auto raw=bias,angles=q;
        if(study=="prepare" && t>=11250 && ramp==750 && sure==100 && advance<900)
            ++advance;
        if(advance){
            const float v=float(advance)/900;
            const float stage=v*v*v*(10+v*(-15+6*v));
            offset=stage*std::clamp(std::min(q[3],q[9])-.12f,0.f,.14f);
            for(int j:{0,6}){
                q[j]+=.47f*offset;
                q[j+3]-=offset;
                q[j+4]+=.53f*offset;
            }
        }
        for(int i:{4,10}){bias[i]+=x;bias[i+1]+=y;}
        const bool ok=pact::Balance::rest(c,s,cfg,t,f);
        q=angles; bias=raw;
        if(ok){
            auto tau=[&](int j){return c.kp[j]*(c.q_des[j]-s.q[j])-c.kd[j]*s.dq[j];};
            load_x+=.03f*(.5f*(tau(4)+tau(10))-load_x);
            load_y+=.03f*(.5f*(tau(5)+tau(11))-load_y);
            float w=0,e=0;
            for(int j=0;j<kNumJoints;++j){float v=tau(j);w+=std::abs(v*s.dq[j]);e+=v*v;}
            watts+=.03f*(w-watts);effort+=.03f*(e-effort);
            // A measured transfer condition only. The independent deadline always wins.
            const bool ready=ramp==750 && (study!="prepare" || advance==900)
                && sure==100 && boost<1e-5f && detector<.65f
                && watts<=ceiling && effort<=base_nm*1.05f;
            terminal=ready?std::min(terminal+1,100):0;
        }
        return ok;
    }
};
}
