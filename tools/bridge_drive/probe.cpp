// Regression checks for the production include used by the full-body overlay.
#include "link.hpp"
#include <cassert>
#include <limits>
using bridge::Joint;
using bridge::Receiver;
using Servo=std::array<float,29>;

int main() {
    Servo pos{},speed{},want{};
    Joint zero{},ff{},bias{};
    want[0]=.04f;want[3]=-.04f;want[4]=-.10f;
    ff[0]=1.f;ff[3]=-2.f;ff[4]=.5f;
    bias[0]=.01f;bias[3]=.02f;bias[4]=-.01f;
    // Commit the clipped values, not the unbounded peer. The following
    // catch-up is limited even if the previous internal request was larger.
    Receiver x;
    x.observe(pos,speed,want);
    const auto first=x.step(bias,ff,0,20,68,8,true,true);
    assert(first!=zero);
    x.commit(zero);
    auto held=x.step(bias,ff,0,20,68,10,false,true);
    for(float v:held)assert(std::abs(v)<=.950001f);
    auto skip=x.step(bias,ff,0,24,68,8,true,true);
    assert(skip!=zero);
    // Malformed packet sequences fail closed and consume observations.
    for(int fault=0;fault<15;++fault) {
        Receiver r;
        r.observe(pos,speed,want);
        assert(r.step(bias,ff,0,20,68,8,true,true)==first);
        Joint now=ff,q=bias;
        Servo p=pos,v=speed,w=want;
        int phase=20,age=10,side=0;
        bool enable=true,fresh=false;
        switch(fault) {
            case 0: fresh=true;break;                // duplicate
            case 1: phase=18;age=12;fresh=true;break; // older send
            case 2: age=8;break;                     // frozen age
            case 3: age=26;break;
            case 4: age=-1;break;
            case 5: side=1;break;                    // held side changed
            case 6: now[3]=-.4f;break;
            case 7: q[0]=0.f;break;
            case 8: enable=false;break;
            case 9: now[3]=std::numeric_limits<float>::quiet_NaN();break;
            case 10: p[0]=std::numeric_limits<float>::quiet_NaN();break;
            case 11: v[4]=std::numeric_limits<float>::infinity();break;
            case 12: w[3]=11.f;break;
            case 13: phase=26;fresh=true;age=8;break;
            case 14: now[4]=3.1f;break;
        }
        r.observe(p,v,w);
        assert(r.step(q,now,side,phase,68,age,fresh,enable)==zero);
        assert(r.step(bias,ff,0,20,68,10,false,true)==zero);
        r.observe(pos,speed,want);
        assert(r.step(bias,ff,0,20,68,8,true,true)==first);
    }

    pulse::Receiver ref,nominal;
    Receiver locked,other,variable,mirror,blind;
    bool differs=false;
    int last=-1;
    for(int k=0;k<118;++k){
        const int phase=6*(k/3), age=8+2*k-phase;
        Joint b{},torque{};
        Servo state{},vel{},cmd{};
        for(int j:{0,3,4}){
            b[j]=b[6+j]=float(.03*std::sin(.03*phase+j));
            torque[j]=torque[6+j]=float(2.5*std::sin(.06*phase+j));
            state[j]=state[6+j]=float(.04*std::sin(.05*k));
            cmd[j]=cmd[6+j]=float(.1*std::cos(.05*k+j));
            vel[j]=vel[6+j]=float(std::cos(.05*k));
        }
        for(auto* r:{&locked,&other,&variable,&mirror})r->observe(state,vel,cmd);
        ref.observe(state,vel,cmd);nominal.observe(state,vel,cmd);
        const bool fresh=phase!=last;
        last=phase;
        const auto a=ref.step(b,torque,0,phase,68,age,fresh,true);
        const auto y=variable.step(b,torque,0,phase,68,age,fresh,true);
        const auto m=mirror.step(b,torque,1,phase,68,age,fresh,true);
        differs|=a!=y;
        for(int j=0;j<6;++j){
            assert(m[j]==0.f && y[6+j]==0.f && m[6+j]==y[j]);
            assert(std::abs(y[j])<=std::abs(torque[j]) && y[j]*torque[j]>=0);
        }
        assert(locked.step(b,torque,0,2*k,68,16,true,true)==
               nominal.step(b,torque,0,2*k,68,16,true,true));
        const auto ideal=other.step(b,torque,0,2*k,68,0,true,true);
        for(int j=0;j<6;++j)assert(ideal[j]==torque[j]);
        // Without a local observation the planner sees exactly Pulse.
        static pulse::Receiver unobserved;
        assert(blind.step(b,torque,0,phase,68,age,fresh,true)==
               unobserved.step(b,torque,0,phase,68,age,fresh,true));
    }
    assert(differs);
    return 0;
}
