#pragma once
namespace harbor {
// Capture is inherited from Bridge. No interface to the environment support.
struct Settle {
    int ticks{},settled{};
    float travel{};
    template<class Owner, class State, class Support>
    void update(const std::string& mode, Owner& a, const State& s,const Support& f) {
        if(!a.owner_ticks || mode=="passive")return;
        const bool calm=f.confidence>.98f && f.weight>.25f && f.weight<.75f &&
            s.projected_gravity[2]<-.98f && std::hypot(f.vx,f.vy)<.055f &&
            std::hypot(a.dp,a.dr)<.18f;
        settled=calm?std::min(80,settled+1):0;
        if(settled==80 && ticks<600)++ticks;
        const float u=ticks/600.f;
        travel=-.28f*std::clamp(u*u*u*(10+u*(-15+6*u)),0.f,1.f);
        a.extension=travel;
    }
};
}
