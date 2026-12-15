#pragma once
#include "pact_hold/balance.hpp"

namespace accord {
using namespace supermimic;
struct Shift: pact::Balance {
    const std::string study=std::getenv("ACCORD_ARM");
    int sure{},ramp{};
    float x{},y{},load_x{},load_y{},target_x{},target_y{};
    template<class Config, class Support>
    bool rest(G1LowCmd& c,const G1LowState& s,const Config& cfg,int t,const Support& f){
        if(study!="pact" && study!="accord" && study!="damp")return false;
        if(t<10400 || study=="pact" || study=="damp")
            return pact::Balance::rest(c,s,cfg,t,f);
        const bool quiet=boost<1e-5f && detector<.65f && f.weight>.25f &&
            f.weight<.75f && f.confidence>.98f && s.projected_gravity[2]<-.98f;
        sure=quiet?std::min(sure+1,100):0;
        // Estimate average supporting ankle effort from past PD commands.
        // Freeze the transition when the kinematic support check is lost.
        if(t>=10500 && sure==100 && ramp<500){
            if(!ramp){
                target_x=std::clamp(.20f*load_x,-.85f,.85f);
                target_y=std::clamp(.08f*load_y,-.25f,.25f);
            }
            ++ramp;
            const float u=float(ramp)/500;
            const float w=u*u*u*(10+u*(-15+6*u));
            x=w*target_x; y=w*target_y;
        }
        auto effort=bias;
        for(int i:{4,10}){bias[i]+=x;bias[i+1]+=y;}
        const bool ok=pact::Balance::rest(c,s,cfg,t,f);
        bias=effort;
        if(ok){
            auto tau=[&](int j){return c.kp[j]*(c.q_des[j]-s.q[j])-c.kd[j]*s.dq[j];};
            load_x+=.03f*(.5f*(tau(4)+tau(10))-load_x);
            load_y+=.03f*(.5f*(tau(5)+tau(11))-load_y);
        }
        return ok;
    }
};
}
