// Native three-coordinate bench. The controller sees only delayed measurements,
// the host trajectory and the declared delivery budget. Local servo uses fresh q,dq.
#include "arc_rt/inverse.hpp"
#include "span_rt/drive.hpp"
#include "cadence_rt/dynamic.hpp"
#include "servo_stress.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using Triple=std::array<double,3>;
using Joint=std::array<float,12>;
using Input=std::array<float,116>;
using Config=supermimic::G1RealtimeController::Config;
constexpr int ids[]{0,3,4};
constexpr double dt=.002;

bool boundaries(const Config& cfg) {
    span::Drive a;
    Input x{};
    x[111]=8; x[112]=1; x[115]=8;
    Joint q{},v{},acc{},none{};
    q[3]=.01f; v[3]=1; acc[3]=60;
    const auto first=a.step(x,cfg,8,q,v,acc,true);
    if (first[3]<.59f || first[9]!=0) return false;
    for (int f=0;f<9;++f) {
        auto s=x;
        float budget=8;
        auto h=acc;
        switch(f) {
          case 0:s[115]=52; break;
          case 1:s[111]=-1; break;
          case 2:s[112]=0; break;
          case 3:h[0]=std::numeric_limits<float>::quiet_NaN(); break;
          case 4:budget=24; break;
          case 5:s[0]=std::numeric_limits<float>::infinity(); break;
          case 6:h[3]=1001; break;
          case 7:s[111]=32; break;
          case 8:break;
        }
        if (a.step(s,cfg,budget,q,v,h,f!=8)!=none || a.step(x,cfg,8,q,v,acc,true)!=first) return false;
    }
    if (a.step(x,cfg,8,none,none,none,true)!=none || a.step(x,cfg,8,q,v,acc,true)!=first) return false;
    a.reset();
    Joint prev{};
    for (int i=0;i<50;++i) {
        const auto y=a.step(x,cfg,8,q,v,acc,true);
        if (std::abs(y[3]-prev[3])>.600001f || y[3]>4.f) return false;
        prev=y;
    }
    if (!(prev[3]>0.f)) return false;
    x[27]=cfg.torque_limit[3]/cfg.kp[3];
    if (a.step(x,cfg,8,q,v,acc,true)[3]!=0.f) return false;
    x[27]=0;
    q[9]=q[3]; v[9]=v[3]; acc[9]=acc[3];
    a.reset();
    for (int i=0;i<15;++i) {
        const auto y=a.step(x,cfg,8,q,v,acc,true);
        for (int j:ids) if (y[j]!=y[j+6]) return false;
    }
    a.reset();
    for (int j:ids) {
        a.reset();
        Joint high{};
        high[j]=6;
        for (int i=0;i<10;++i) {
            const auto y=a.step(x,cfg,8,none,high,none,true);
            if (i==9 && !(y[j]>0 && y[j]<=std::min(4.f,.06f*cfg.torque_limit[j])+1e-5)) return false;
        }
    }
    return true;
}

int run(const Config& cfg, int n) {
    int enabled,lag,dynamic;
    double knee,damping,drag,play,motor_ms;
    if (!(std::cin>>enabled>>lag>>dynamic>>knee>>damping>>drag>>play>>motor_ms)
        || n<1 || n>1000 || lag<0 || motor_ms<0 || enabled<0 || enabled>2) return 2;
    Triple inv[3],gravity[3];
    for(auto& row:inv) for(auto& c:row) std::cin>>c;
    for(auto& row:gravity) for(auto& c:row) std::cin>>c;
    std::vector<Joint> q(n),ff(n);
    std::vector<Triple> a(n+1),vel(n+1);
    Triple motor{};
    arc::Inverse compensation;
    span::Drive alternative;
    cadence::Dynamic drive;
    drive.configure(dynamic?"dynamic":"nominal");
    supermimic::ServoStress<3> servo(play,drag,{});
    const double alpha=motor_ms?1.-std::exp(-dt*1000/motor_ms):1.;
    // Only the plant sees the link schedule. Newer arrivals supersede stale packets.
    std::vector<int> due(n,-1);
    int rx=0;
    for (int k=0;k<n;++k) {
        int delay;
        if (!(std::cin>>delay) || delay<0 || delay>20) return 10;
        if (k+delay<n) due[k+delay]=k;
        Joint dq{},ddq{};
        for (int j:ids) if (!(std::cin>>q[k][j]>>dq[j]>>ddq[j])) return 3;
        const int source=std::max(0,k-lag);
        Input x{};
        x[111]=2*(k-source); x[112]=1; x[115]=x[111]+2*(k%10);
        for (int i=0;i<3;++i) {
            const int j=ids[i];
            x[j+24]=i==1?knee:0.;
            x[j]=x[j+24]+a[source][i];
            x[j+12]=vel[source][i];
        }
        ff[k]=enabled==2? alternative.step(x,cfg,lag?8.f:0.f,q[k],dq,ddq,true):
            compensation.step(x,cfg,lag?8.f:0.f,q[k],dq,ddq,enabled);
        rx=std::max(rx,due[k]);
        Triple rhs{};
        int clipped=0;
        for (int i=0;i<3;++i) {
            const int j=ids[i];
            const double cap=cfg.torque_limit[j];
            if (!(std::abs(ff[k][j])<=std::min(.06*cap,4.)+1e-6)) return 4;
            const auto g=servo.apply(i,q[rx][j],vel[k][i],cap,false);
            const double demand=cfg.kp[j]*(g.reference-a[k][i])-cfg.kd[j]*vel[k][i]+ff[rx][j];
            clipped+=std::abs(demand)>cap;
            motor[i]=drive.apply(j,std::clamp(demand,-cap,cap),vel[k][i],cap,motor[i],alpha);
            rhs[i]=motor[i]+g.passive_nm-damping*vel[k][i];
            for (int p=0;p<3;++p) rhs[i]-=gravity[i][p]*a[k][p];
        }
        for (int i=0;i<3;++i) {
            double acc=0.;
            for (int p=0;p<3;++p) acc+=inv[i][p]*rhs[p];
            vel[k+1][i]=vel[k][i]+acc*dt;
            a[k+1][i]=a[k][i]+dt*vel[k+1][i];
            if (!(std::abs(a[k+1][i])<1.)) return 5;
            std::cout<<a[k][i]<<' '<<ff[k][ids[i]]<<' '<<motor[i]<<' ';
        }
        std::cout<<clipped<<' '<<drive.stats().dynamic_clipped<<' '<<rx<<'\n';
    }
    return drive.stats().invalid_inputs?6:0;
}
} // namespace

int main() {
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    std::cout.precision(17);
    Config cfg{};
    cfg.kp.fill(1); cfg.kd.fill(0); cfg.torque_limit.fill(1);
    for (int j:ids) {
        if (!(std::cin>>cfg.kp[j]>>cfg.kd[j]>>cfg.torque_limit[j])) return 7;
        cfg.kp[6+j]=cfg.kp[j]; cfg.kd[6+j]=cfg.kd[j]; cfg.torque_limit[6+j]=cfg.torque_limit[j];
    }
    if (!boundaries(cfg)) return 8;
    int n;
    while (std::cin>>n) if (const int rc=run(cfg,n)) return rc;
    return std::cin.eof()?0:9;
}
