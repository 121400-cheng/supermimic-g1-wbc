#pragma once
#include <array>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace tide {
class Load {
    const int trip_=(std::stoi(std::getenv("SPAN_BLACKOUT"))+30)/2;
    const int force_=std::stoi(std::getenv("TIDE_FORCE"));
    std::ofstream log_{std::getenv("TIDE_LOAD")};
public:
    Load(){
        if(force_<0 || force_>120) throw std::invalid_argument("Invalid load");
        log_.exceptions(std::ios::badbit|std::ios::failbit);
        log_<<"tick,fx,fy,mass\n"<<std::setprecision(15);
    }
    template<class Plant>
    void apply(Plant& plant,int tick){
        int t=tick-trip_;
        double fx=0,fy=0;
        constexpr int start[]={2410,3570,4940,6040};
        constexpr double x[]={.6,0,-.8,0};
        constexpr double y[]={-.8,-1,.6,1};
        for(int i=0;i<4;++i){
            int dt=t-start[i];
            if(dt<0 || dt>=50) continue;
            fx=x[i]*force_;
            fy=y[i]*force_;
        }
        const double mass=plant.horizontal_load(fx,fy);
        if(t>=0) log_<<tick<<','<<fx<<','<<fy<<','<<mass<<'\n';
    }
};
} // namespace tide
