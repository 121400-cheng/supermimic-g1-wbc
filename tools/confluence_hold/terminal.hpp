#pragma once

namespace confluence {

// Late posture change, kept entirely inside Bridge's independent owner.
// The controller sees only fresh local packets and the support estimator.
struct Terminal {
    int ticks{}, settled{};
    float travel{};
    template<class Owner, class State, class Support>
    void update(const std::string& mode, Owner& a, const State& s, const Support& f) {
        if(!a.owner_ticks || mode=="bridge" || mode=="straight" || mode=="sling")return;
        const bool quiet=f.confidence>.98f && f.weight>.25f && f.weight<.75f &&
            s.projected_gravity[2]<-.98f && std::hypot(f.vx,f.vy)<.055f &&
            std::hypot(a.dp,a.dr)<.18f;
        settled=quiet ? std::min(80,settled+1) : 0;
        if(settled==80 && ticks<750) ++ticks;
        const float v=float(ticks)/750;
        const float k=std::min(a.q[3],a.q[9]);
        // Avoid locking either knee, including one stance leg on a stair.
        float goal=std::clamp(k-.060f,0.f,.255f);
        if(mode=="lower")goal=-.135f;
        if(mode=="partial")goal=std::clamp(k-.10f,0.f,.19f);
        travel=goal*std::clamp(v*v*v*(10.f+v*(-15.f+6.f*v)),0.f,1.f);
        a.extension=travel;
    }
};
} // namespace confluence
