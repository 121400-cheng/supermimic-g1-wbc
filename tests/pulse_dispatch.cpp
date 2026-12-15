// Deterministic planner double to exercise the production dispatch state machine.
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <string>
#include <stdexcept>
#include <thread>
#include <atomic>
#include <chrono>
namespace tide { struct History {}; }
namespace anchor { struct Body {}; }
namespace pact {
struct Robot {const Robot* model() const {return this;} void clone(const Robot*){}};
inline thread_local Robot robot;
}
namespace reach {
using Packet=std::array<float,116>;
using JointPath=std::array<double,6>;
struct Options {const anchor::Body* body{};const JointPath* prepared{};};
struct Info {};
struct Motion {int stage{},rejected{};};
struct Trace {
    const std::array<float,29> *angles{},*pGain{},*dGain{};
    const anchor::Body* motion{};
    const JointPath* prepared{};
    float check{};
};
struct Planner {
    int revision{};
    bool locked{};
    int epoch() const {return revision;}
    bool adopt(const Planner& other){return other.epoch()==revision && !locked;}
    Motion step(const Packet&,int side,float,float bus,bool,bool,Info&,Trace& t,const tide::History&,Options o){
        if(side<0)return {};
        assert(t.motion==o.body && o.body && t.angles && t.pGain && t.dGain);
        t.check=bus+(*t.angles)[0]+(*t.pGain)[0]+(*t.dGain)[0]+(*o.prepared)[0];
        return locked ? Motion{0,5}:Motion{1,0};
    }
};
}
#include "../tools/pulse_rt/dispatch.hpp"

struct Job {
    uint64_t key{},value{};
    void solve(){value=key*13+27;}
};

void stress(){
    pulse::Mailbox<Job> box;
    box.start([]{});
    for(unsigned n=0;n<30000;++n){
        auto* p=box.writable();
        assert(p);
        p->key=n;
        box.post(true);
        assert(!box.writable());
        while(!box.read())std::this_thread::yield();
        assert(box.read()->value==13*n+27);
        box.release();
    }
    box.post(true); // shutdown with a job still in flight
}

struct Event : reach::Trace,reach::DispatchLog {
    reach::Motion plan{};
    reach::Info lip{};
    int applied_hit{-1};
    float actuator{8},lag_ms{8},chosen{};
    struct {int hit{-1};float eta_ms{92};} adaptive;
};
void test(int fault){
    using namespace reach;
    Dispatch dispatch(fault==1?"stall":"pulse");
    Planner planner;
    anchor::Body body;
    Packet packet{};
    JointPath seed{};
    std::array<float,29> q{},kp{},kd{};
    q[0]=1;kp[0]=2;kd[0]=3;seed[0]=4;
    auto call=[&](int t){
        Event e;
        e.angles=&q;e.pGain=&kp;e.dGain=&kd;
        if(t==0)e.applied_hit=e.adaptive.hit=1;
        if(t==1){
            q[0]=kp[0]=kd[0]=seed[0]=1000;
            if(fault==2)planner.revision++;
            if(fault==3)dispatch.reset();
            if(fault==4)e.adaptive.hit=0;
            if(fault==5)packet[115]=52;
            if(fault==6)planner.locked=true;
            if(fault==7){e.adaptive.hit=1;e.adaptive.eta_ms=45;}
            if(fault==9)e.adaptive.hit=e.applied_hit=1;
        }
        dispatch.step(planner,{},body,packet,e,!(t==1 && fault==8),t,{&body,&seed});
        return e;
    };
    if(fault==10)planner.locked=true;
    auto start=call(0);
    assert(start.planPost==1 && !start.planAdmit && !start.planRead);
    int done=0;
    for(int k=1;k<10;k++){
        auto r=call(k);
        if(fault==9 && k==1)assert(r.planBlocked && !r.planPost);
        if(!r.planRead){assert(!r.planAdmit);continue;}
        done++;
        if(fault==0 || fault==9){
            assert(k==3 && r.planAdmit && r.applied_hit==1 && r.chosen==86);
            assert(r.check==24 && !r.angles && !r.motion && !r.prepared);
        } else {
            assert(!r.planAdmit && !r.plan.stage);
            assert(r.planDrop==(fault==1?2:fault==6?4:fault==10?3:1));
        }
    }
    assert(done==1);
}
#include "../tools/pulse_guard/check.hpp"
void surfaceTest(){
    struct Terrain {double left,right,deck;};
    Terrain old{.10,.33,-.72},cur{.092,.322,-.72};
    reach::Packet x{},y{};
    const auto reason=[&]{return pulse::mismatch(cur,old,x,y,.008);};
    assert(reason()==0);
    cur.right+=.1;assert(reason()==1);cur.right-=.1;
    cur.left-=.10;assert(reason()==1);cur.left+=.10;
    cur.deck+=.021;assert(reason()==2);cur.deck-=.021;
    x[10]=.2;assert(reason()==3);x[10]=0;
    y[39]=.07;assert(reason()==4);y[39]=0;
    cur.deck=std::nan("");assert(reason()==2);
}

int main(){
    surfaceTest();
    for(int k=0;k<=10;k++)test(k);
    stress();
    bool caught=false;
    try{
        pulse::Mailbox<Job> bad;
        bad.start([]{throw std::runtime_error("injected");});
    }catch(const std::runtime_error&){caught=true;}
    assert(caught);
}
