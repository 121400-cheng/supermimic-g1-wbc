// Receiver tests use only public state. No MuJoCo asset is required.
#include "link.hpp"
#include <cassert>
#include <limits>

using confluence::Joint;
using confluence::Receiver;
using Frame=std::array<float,29>;

int main(){
    Frame q{},v{},goal{};
    Joint b{},ff{},zero{};
    ff[3]=-4.f;
    goal[3]=-.05f;
    Receiver r;
    bridge::Receiver prior;
    auto tick=[&](int phase,int age,bool fresh){
        r.observe(q,v,goal);prior.observe(q,v,goal);
        const auto a=prior.step(b,ff,0,phase,68,age,fresh,true);
        const auto x=r.step(b,ff,0,phase,68,age,fresh,true);
        assert(x[3]*ff[3]>=0 && std::abs(x[3])<=std::abs(ff[3]));
        return std::array{a[3],x[3]};
    };
    for(int phase=30;phase<=40;phase+=2){
        const auto x=tick(phase,8,true);
        assert(x[0]==x[1]);
    }
    ff[3]=-3.4f;
    const auto steady=tick(42,8,true);
    assert(steady[0]==steady[1]);
    // A 0.6 N m / send drop and an excess age of 4 ms.
    // Available 3.4 - 2 * 0.6 + 0.94 = 3.14. Bounded by the bridge request.
    tick(42,10,false);
    auto ahead=tick(42,12,false);
    assert(std::abs(ahead[1]+3.14f)<.00001f && ahead[1]>ahead[0]);
    ff[3]=.9f;
    // A reversal authorizes zero immediately, even though it costs >0.95.
    const auto crossed=tick(48,8,true);
    assert(crossed[1]==0.f);
    r.commit(zero);
    ff[3]=4.f;
    assert(std::abs(tick(50,8,true)[1])<=.950001f);
    ff[3]=.01f;
    assert(tick(52,8,true)[1]<=.01f);
    r.commit(zero);
    Joint invalid{};invalid[3]=std::numeric_limits<float>::quiet_NaN();
    r.commit(invalid);
    assert(r.step(b,ff,0,52,68,10,false,true)==zero);
    // A blind planning pass must preserve Pulse even for an elevated age.
    Receiver planner;
    pulse::Receiver plain;
    bool used=false;
    int prev=-1;
    Receiver left,right;
    for(int k=0;k<113;++k){
        int phase=8*(k/4),age=8+2*k-phase;
        bool fresh=prev!=phase;
        prev=phase;
        for(int j:{0,3,4}){
            ff[j]=ff[j+6]=float(2.7*std::sin(.06*phase+.3*j));
            b[j]=b[j+6]=float(.03*std::cos(.07*phase+.15*j));
            goal[j]=goal[j+6]=float(.09*std::sin(.03*phase+.15*j));
        }
        assert(planner.step(b,ff,0,phase,68,age,fresh,true)==
               plain.step(b,ff,0,phase,68,age,fresh,true));
        left.observe(q,v,goal);right.observe(q,v,goal);
        auto a=left.step(b,ff,0,phase,68,age,fresh,true);
        auto c=right.step(b,ff,1,phase,68,age,fresh,true);
        for(int j=0;j<6;++j){
            assert(a[j]==c[j+6] && a[j+6]==0.f && c[j]==0.f);
            assert(a[j]*ff[j]>=0 && std::abs(a[j])<=std::abs(ff[j]));
            used|=a[j]!=0.f;
        }
    }
    assert(used);
    return 0;
}
