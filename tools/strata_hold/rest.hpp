#pragma once
#include "tempo_hold/catch.hpp"

// Local powered support. No contact labels, global pose or injected load.
namespace strata {
using namespace supermimic;
struct Rest:tempo::Catch {
    static constexpr int begin=7500, steps=1000;
    int ready{},progress{};
    float extension{};
    const std::string arm=std::getenv("STRATA_ARM");
    template<class Config, class Support>
    bool rest(G1LowCmd& c,const G1LowState& s,const Config& cfg,int t,const Support& odom){
        if(arm=="tempo" || arm=="damp")return adapt(c,s,cfg,t,odom);
        if(arm!="strata")return false;
        if(t<begin-100)return adapt(c,s,cfg,t,odom);
        const bool quiet=boost<1e-5f && detector<.65f && odom.weight>.10f &&
            odom.weight<.90f && odom.confidence>.98f && s.projected_gravity[2]<-.98f;
        ready=quiet?std::min(ready+1,100):0;
        if(t<begin)return adapt(c,s,cfg,t,odom);
        if(progress<steps && ready==100)++progress;
        const float u=float(progress)/steps;
        const float w=(u*u*u)*(10+u*(-15+6*u));
        const auto ref=q, effort=bias;
        extension=w*std::clamp(std::min(q[3],q[9])-.14f,0.f,.10f);
        for(int j:{0,6}){
            q[j]+=.47f*extension;
            q[j+3]-=extension;
            q[j+4]+=.53f*extension;
        }
        for(int j:{0,1,2,4,5}){
            const float swap=.4f*w*(bias[j]-bias[j+6]);
            bias[j]-=swap;
            bias[j+6]+=swap;
        }
        const bool ok=adapt(c,s,cfg,t,odom);
        q=ref; bias=effort;
        return ok;
    }
};
}
