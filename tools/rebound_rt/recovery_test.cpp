#include "recovery.hpp"
#include <cassert>
#include <random>

int main() {
    using namespace rebound;
    Config c;
    c.action_scale.fill(.35f);
    c.kp.fill(60.f);
    c.kd.fill(3.f);
    c.torque_limit.fill(50.f);
    Packet x{};
    x[29]=-1; x[930]=.8f;
    x[997]=-9; x[998]=-9;
    std::array<Contact,2> feet{};
    feet[0].wall=.9f; feet[1].support=.9f;
    Action a{};
    Recovery response("rebound",c);
    assert(response.respond(x,a,feet).peak==0);
    x[997]=-.1f; x[998]=.2f;
    auto result=response.respond(x,a,feet);
    assert(result.unload>0 && result.balance>0 && a[3]>0);
    const auto initial=a;
    for (int j=12;j<29;++j) assert(a[j]==0);
    feet[0].wall=0; feet[0].release=1;
    assert(response.respond(x,a,feet).unload==0);
    for (int i=0; i<7; ++i) result=response.respond(x,a,feet);
    assert(result.peak==0);
    response.reset();
    assert(response.respond(x,a,feet).peak==0);
    feet[0].wall=.9f; feet[0].release=0;
    a={};
    Recovery inert("relay",c);
    assert(inert.respond(x,a,feet).peak==0 && a==Action{});
    Recovery lift("unload",c), balance("balance",c);
    const auto u=lift.respond(x,a,feet);
    assert(u.unload>0 && u.balance==0);
    a={};
    const auto b=balance.respond(x,a,feet);
    assert(b.unload==0 && b.balance>0);
    // Unequal side scores, stale terrain and threshold behavior.
    feet[1].wall=.8f;
    assert(response.respond(x,a,feet).peak==0);
    feet[1].wall=0;
    std::swap(feet[0],feet[1]);
    a={};
    response.reset();
    result=response.respond(x,a,feet);
    assert(result.unload>0 && a[9]==initial[3]);
    x[997]=x[998]=-9;
    for(int k=0;k<12;++k) result=response.respond(x,a,feet);
    assert(result.peak==0);
    x[997]=-.15f; x[998]=.15f;
    x[930]=0;
    assert(response.respond(x,a,feet).peak==0);
    x[930]=.8f;
    // Independent verification of first-command PD and slew bounds for both legs.
    std::mt19937 rng(847);
    std::uniform_real_distribution<float> rnd(-1,1);
    for(int k=0;k<2000;++k) {
        for(int j=0;j<12;++j) {
            x[321+j]=rnd(rng);
            x[611+j]=18*rnd(rng);
            x[901+j]=3*rnd(rng);
            a[j]=4*rnd(rng);
        }
        std::swap(feet[0],feet[1]);
        const auto old=a;
        result=response.respond(x,a,feet);
        assert(result.peak<=.065001f);
        for(int j=0;j<12;++j) {
            const float before=old[j]*c.action_scale[j], after=a[j]*c.action_scale[j];
            const float last=x[901+j]*c.action_scale[j];
            assert(std::abs(after-before)<=.065001f);
            assert(std::abs(after-last)<=std::max(.14f,std::abs(before-last))+1e-6f);
            for (float dt : {0.f,.02f}) {
                auto torque=[&](float cmd){
                    return std::abs(c.kp[j]*(cmd-x[321+j]-dt*x[611+j])-c.kd[j]*x[611+j]);
                };
                assert(torque(after)<=std::max(torque(before),.90f*c.torque_limit[j])+5e-5f);
            }
        }
    }
}
