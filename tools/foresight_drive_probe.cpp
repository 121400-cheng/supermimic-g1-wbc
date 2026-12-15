// Isolated 2 ms sagittal joint fixture with transmitted targets and local PD.
// No MuJoCo state, contact oracle or actuator ground truth reaches Lead.
#include "foresight_rt/lead.hpp"
#include "cadence_rt/dynamic.hpp"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>

using Config = supermimic::G1RealtimeController::Config;
using namespace foresight;

namespace {
constexpr int frames=2500;
constexpr int knee=3;
constexpr double kp=99.09842777666111, kd=6.308801853496639, limit=20.;
constexpr double dt=.002, inertia=.085;

Config config() {
    Config cfg{};
    cfg.kp.fill(kp); cfg.kd.fill(kd); cfg.torque_limit.fill(limit);
    return cfg;
}
bool blank(const Offsets& o) {
    return o.lead==std::array<float,12>{} && o.residual==std::array<float,12>{};
}
bool boundaries() {
    LeadInput x{};
    auto cfg=config();
    x[111]=8; x[112]=1; x[115]=10;
    x[24+knee]=.15f;
    x[12+knee]=1.0f;
    Lead d;
    const auto first=d.step(x,cfg,8,0,true);
    if (first.residual[knee]==0 || first.residual[6+knee]!=0 || first.lead[knee]!=0) return false;
    for (int k=1;k<=36;++k) {
        const auto r=d.step(x,cfg,8,-1,true);
        if ((r.residual[knee]!=0.f)!=(k<36)) return false;
    }
    d.reset();
    if (first.residual!=d.step(x,cfg,8,0,true).residual) return false;
    if (!blank(d.step(x,cfg,8,-1,false)) || !blank(d.step(x,cfg,8,-1,true))) return false;
    for (int kind=0;kind<10;++kind) {
        LeadInput bad=x;
        auto local=cfg;
        float budget=8;
        int event=0;
        switch (kind) {
          case 0: bad[112]=0; break;
          case 1: bad[115]=52; break;
          case 2: bad[111]=-1; break;
          case 3: bad[111]=21; break;
          case 4: budget=-1; break;
          case 5: budget=21; break;
          case 6: bad[0]=std::numeric_limits<float>::quiet_NaN(); break;
          case 7: event=2; break;
          case 8: local.torque_limit[knee]=0; break;
          case 9: bad[111]=0; budget=0; break;
        }
        d.step(x,cfg,8,0,true);
        if (!blank(d.step(bad,local,budget,event,true)) || !blank(d.step(x,cfg,8,-1,true)))
            return false;
    }
    for (int i=0; i<12; ++i) {
        x[24+knee]+=.07f; // saturating PD request should block both offsets
        const auto r=d.step(x,cfg,8,0,true);
        if (i>=1 && (r.lead[knee]!=0.f || r.residual[knee]!=0.f)) return false;
    }
    return true;
}

int experiment(int period, int sensor, int receive, float estimate_ms, int dynamic, int disturbed, int mode) {
    if (period<=0 || sensor<0 || receive<0 || mode<0 || mode>2) return 10;
    Lead model;
    cadence::Dynamic drive;
    drive.configure(dynamic?"dynamic":"nominal");
    auto cfg=config();
    std::array<double,frames+1> angle{}, velocity{}, command{};
    double motor=0;
    const double pole=1.-std::exp(-dt/.004);
    const auto ref=[&](int i) { return .080*std::sin(2*std::numbers::pi*i/period); };
    for (int i=0;i<frames;++i) {
        LeadInput x{};
        const int source=std::max(0,i-sensor);
        x[knee]=static_cast<float>(angle[source]);
        x[12+knee]=static_cast<float>(velocity[source]);
        x[24+knee]=static_cast<float>(ref(i-i%10));
        x[111]=static_cast<float>(2*(i-source));
        x[112]=1.f;
        x[115]=static_cast<float>(2*(i-std::max(0,i-i%10-sensor)));
        // Public synthetic marker. The actual disturbance is a separate input to the plant.
        const int phase=i%250;
        const int pulse=disturbed && phase==75 ? 0 : -1;
        const auto offset=model.step(x,cfg,estimate_ms,pulse,mode==2);
        const double lead=mode ? offset.lead[knee] : 0.;
        const double residual=mode==2 ? offset.residual[knee] : 0.;
        if (std::abs(lead)>.006001 || std::abs(residual)>.003001) return 11;
        command[i]=x[24+knee]+lead+residual;
        const double target=i>=receive ? command[i-receive] : 0.;
        const double tau=kp*(target-angle[i])-kd*velocity[i];
        motor=drive.apply(knee,std::clamp(tau,-limit,limit),velocity[i],limit,motor,pole);
        const double load=disturbed && phase>=90 && phase<100 ? -24. : 0.;
        velocity[i+1]=velocity[i]+dt*(motor+load)/inertia;
        angle[i+1]=angle[i]+dt*velocity[i+1];
        if (!std::isfinite(angle[i+1]) || std::abs(angle[i+1])>1.) return 12;
        std::cout << ref(i) << ' ' << angle[i] << ' ' << tau << ' ' << motor << ' '
                  << lead << ' ' << residual << ' ' << drive.stats().dynamic_clipped << '\n';
    }
    return drive.stats().invalid_inputs ? 13 : 0;
}
} // namespace

int main() {
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    std::cout << std::setprecision(17);
    if (!boundaries()) return 1;
    int rows;
    if (!(std::cin>>rows) || rows<1 || rows>1000000) return 2;
    for (int i=0; i<rows; ++i) {
        LeadInput x{};
        const int side=i%2;
        for (int base : {0,12,24}) for (int j : {0,3,4})
            if (!(std::cin >> x[base+6*side+j])) return 3;
        const auto y=Lead::predict16(x,side);
        std::cout << y[0] << ' ' << y[1] << ' ' << y[2] << '\n';
    }
    int period,sensor,receive,dynamic,disturbed,mode;
    float estimate;
    while (std::cin>>period>>sensor>>receive>>estimate>>dynamic>>disturbed>>mode) {
        if (const int rc=experiment(period,sensor,receive,estimate,dynamic,disturbed,mode)) return rc;
    }
    return std::cin.eof()?0:4;
}
