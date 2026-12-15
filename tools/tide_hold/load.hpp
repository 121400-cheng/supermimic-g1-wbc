#pragma once
// External world-frame horizontal load on the pelvis body center of mass.
// The prescribed force never enters the local controller or the observation.
#include <array>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace tide {
class Load {
    const int trip_=(std::stoi(std::getenv("SPAN_BLACKOUT"))+30)/2;
    const int newtons_=std::stoi(std::getenv("TIDE_FORCE"));
    std::ofstream log_{std::getenv("TIDE_LOAD")};
public:
    Load(){
        if(newtons_<0 || newtons_>120) throw std::invalid_argument("Unexpected force");
        log_.exceptions(std::ios::badbit|std::ios::failbit);
        log_<<"tick,fx,fy,mass\n"<<std::setprecision(15);
    }
    template<class Plant>
    void apply(Plant& plant,int tick){
        int t=tick-trip_,fx=0,fy=0;
        for(int i=0;i<4;++i){
            const int dt=t-2500-2000*i;
            if(dt<0 || dt>=50) continue;
            if(i==0 || i==2) fx=i==0?newtons_:-newtons_;
            else fy=i==1?newtons_:-newtons_;
        }
        const double mass=plant.horizontal_load(fx,fy);
        if(t>=0) log_<<tick<<','<<fx<<','<<fy<<','<<mass<<'\n';
    }
};
} // namespace tide
