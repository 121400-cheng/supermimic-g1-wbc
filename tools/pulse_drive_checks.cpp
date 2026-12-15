// Standalone contract checks. No simulator, policy, timestamp service or motor.
#include "link.hpp"
#include <chrono>
#include <limits>

extern "C" int guards(double* times, int repetitions) {
    using Joint = std::array<float,12>;
    using pulse::Receiver;
    Receiver left, right;
    Joint q{}, raw{}, none{};
    q[3]=.021f; raw[3]=3.75f;
    auto tick=[&](int elapsed,int age,bool fresh,bool enabled=true){
        return left.step(q,raw,0,elapsed,68,age,fresh,enabled);
    };
    const auto first=tick(20,8,true);
    if(first[3]<=0.f || first[3]>.950001f)return 1;
    left.commit(raw);
    if(!(tick(22,8,true)[3]>3.f)) return 2;
    for (int i=0;i<11;++i) {
        auto bad=raw;
        int age=8,time=22;
        bool fresh=true;
        switch(i){
            case 0: age=-1; break;
            case 1: age=25; break;
            case 2: bad[3]=std::numeric_limits<float>::quiet_NaN(); break;
            case 3: bad[3]=4.1f; break;
            case 4: bad[4]=3.01f; break;
            case 5: time=240; break;
            case 6: time=20; break;
            case 7: fresh=false;break;
            case 8: fresh=false;time=20;age=10;bad[3]=3.7f;break;
            case 9: time=26; break;
            default: break;
        }
        if(left.step(q,bad,0,time,68,age,fresh,i!=10)!=none)return 3;
        if(tick(20,8,true)!=first)return 4;
    }
    if(tick(20,10,false)==none || tick(20,12,false)==none)return 5;
    if(left.step(q,none,0,26,68,8,true,true)!=none)return 6;
    if(tick(20,8,true)!=first)return 7;
    if(tick(22,8,true,false)!=none || tick(22,10,false)!=none)return 8;
    if(tick(20,0,true)!=raw)return 9;
    left.reset();
    if(tick(20,24,true)==none || tick(20,26,false)!=none)return 10;
    pulse::Sender sender;
    const auto first_sent=sender.step(q,raw,0,20,68,true);
    if(first_sent[3]<=0.f || first_sent[3]>.600001f)return 13;
    sender.commit(raw);
    if(sender.step(q,raw,0,22,68,true)[3]<3.f)return 14;
    for(int i=0;i<8;++i){
        auto changed=q;
        auto effort=raw;
        int t=22;
        switch(i){
            case 0:t=-2;break;
            case 1:changed[4]=std::numeric_limits<float>::quiet_NaN();break;
            case 2:effort[3]=4.1f;break;
            case 3:changed[3]=.07f;break;
            case 4:effort={};break;
            case 5:t=26;break;
            case 6:t=240;break;
            default:break;
        }
        if(sender.step(changed,effort,0,t,68,i!=7)!=none ||
           sender.step(q,raw,0,20,68,true)!=first_sent)return 15;
    }
    // A single servo sample can alter one installation, then expires.
    {
        std::array<float,29> pos{},speed{},command{};
        Receiver a,b;
        Joint effort{};effort[4]=.4f;
        command[4]=-.12f;
        a.observe(pos,speed,command);
        const auto first=a.step(none,effort,0,12,68,8,true,true);
        const auto free=b.step(none,effort,0,12,68,8,true,true);
        if(first[4]>=free[4] || first[4]<=0.f)return 18;
        if(a.step(none,effort,0,14,68,8,true,true)!=free)return 19;
        pos[3]=std::numeric_limits<float>::quiet_NaN();
        a.observe(pos,speed,command);
        if(a.step(none,effort,0,16,68,8,true,true)!=none)return 20;
        pos[3]=0;
        a.observe(pos,speed,command);
        if(a.step(none,effort,0,12,68,8,true,false)!=none ||
           a.step(none,effort,0,12,68,8,true,true)!=free)return 21;
        a.observe(pos,speed,command);
        if(a.step(none,effort,0,12,68,10,false,true)!=first)return 22;
        a.observe(pos,speed,command);
        a.reset();
        if(a.step(none,effort,0,12,68,8,true,true)!=free)return 23;
    }
    // Same physical amplitudes under opposite leg selection, skipped sends
    // and holds. Input channels on the other leg must not become active.
    for(int pass=-1;pass<repetitions;++pass){
        left.reset();right.reset();
        int prev=-1;
        for(int i=0;i<120;++i){
            const int elapsed=2*(i-i%3);
            const int age=8+2*i-elapsed;
            Joint t{},r{};
            for(int j:{0,3,4}){
                t[j]=t[j+6]=float(.034*std::sin(.012*elapsed+j));
                r[j]=r[j+6]=float(2.9*std::sin(.06*elapsed+j));
            }
            const auto a=std::chrono::steady_clock::now();
            const auto value=left.step(t,r,0,elapsed,68,age,prev!=elapsed,true);
            asm volatile("" : : "m"(value) : "memory");
            const auto b=std::chrono::steady_clock::now();
            if(pass>=0)*times++=std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
            const auto mirror=right.step(t,r,1,elapsed,68,age,prev!=elapsed,true);
            prev=elapsed;
            for(int j=0;j<6;++j){
                if(value[j]!=mirror[j+6] || mirror[j]!=0.f || value[j+6]!=0.f)return 11;
                if(!(std::abs(value[j])<=std::abs(r[j]) && value[j]*r[j]>=0.f))return 12;
            }
            left.commit(value);right.commit(mirror);
        }
    }
    for(int pass=-1;pass<repetitions;++pass){
        sender.reset();
        pulse::Sender mirror;
        for (int i=0;i<120;++i){
            Joint bias{},f{};
            for(int j:{0,3,4}){
                bias[j]=bias[j+6]=float(.03*std::sin(i*.04+j));
                f[j]=f[j+6]=float(2.8*std::sin(i*.12+j));
            }
            const auto t=std::chrono::steady_clock::now();
            const auto out=sender.step(bias,f,0,2*i,68,true);
            asm volatile("" : : "m"(out) : "memory");
            const auto u=std::chrono::steady_clock::now();
            if(pass>=0)*times++=std::chrono::duration_cast<std::chrono::nanoseconds>(u-t).count();
            const auto mirrored=mirror.step(bias,f,1,2*i,68,true);
            for(int j=0;j<6;++j){
                if(out[j]!=mirrored[j+6] || out[j+6]!=0.f || mirrored[j]!=0.f)return 16;
                if(!(std::abs(out[j])<=std::abs(f[j]) && out[j]*f[j]>=0.f))return 17;
            }
        }
    }
    return 0;
}
