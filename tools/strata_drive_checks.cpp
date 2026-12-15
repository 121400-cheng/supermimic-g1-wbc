// Standalone contract checks. No simulator, policy, timestamp service or motor.
#include "receiver.hpp"
#include <chrono>
#include <limits>

extern "C" int guards(double* times, int repetitions) {
    using Joint = std::array<float,12>;
    using strata::Receiver;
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
    return 0;
}
