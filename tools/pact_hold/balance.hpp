#pragma once
#include "strata_hold/rest.hpp"

namespace pact {
using namespace supermimic;
struct Balance: strata::Rest {
    template<class Config, class Support>
    bool rest(G1LowCmd& c,const G1LowState& s,const Config& cfg,int t,const Support& odom){
        if(arm=="strata") return strata::Rest::rest(c,s,cfg,t,odom);
        if(!(arm=="pact" || arm=="oldcap" || arm=="column")) return false;
        if(t<begin-100)return adapt(c,s,cfg,t,odom);
        const bool quiet=boost<1e-5f && detector<.65f && odom.weight>.10f &&
            odom.weight<.90f && odom.confidence>.98f && s.projected_gravity[2]<-.98f;
        ready=quiet?std::min(ready+1,100):0;
        if(t<begin)return adapt(c,s,cfg,t,odom);
        if(progress<steps && ready==100)++progress;
        const float u=float(progress)/steps;
        const float w=(u*u*u)*(10+u*(-15+6*u));
        const auto ref=q, effort=bias;
        // Pact redistributes static effort while retaining the existing pose.
        // The separate column experiment tests a larger postural change.
        const float target=arm=="column"?.19f:0.f;
        extension=w*std::clamp(std::min(q[3],q[9])-.09f,0.f,target);
        for(int j:{0,6}){
            q[j]+=.47f*extension;
            q[j+3]-=extension;
            q[j+4]+=.53f*extension;
        }
        // Read the original paired biases once. Do not integrate old offsets.
        for(int j=0;j<6;++j){
            if(arm=="column" && j==3)continue;
            const float fraction=arm=="column"?.4f:.5f;
            const float swap=fraction*w*(bias[j]-bias[j+6]);
            bias[j]-=swap;
            bias[j+6]+=swap;
        }
        struct Caps{std::array<float,kNumJoints> torque_limit;};
        Caps reduced{cfg.torque_limit};
        // Reserve only the four ankle channels. Original limits are used by
        // the outer request monitor, hard projection and actuator model.
        if(arm!="oldcap")
            for(int j:{4,5,10,11})reduced.torque_limit[j]*=.26f/.285f;
        const bool ok=adapt(c,s,reduced,t,odom);
        q=ref; bias=effort;
        return ok;
    }
};
}
