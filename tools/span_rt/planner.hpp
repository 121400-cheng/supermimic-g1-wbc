#pragma once
#include "../arc_rt/swing.hpp"

namespace span {
using arc::Vec;
using arc::Frame;
using arc::Motion;
using arc::fifth;
using arc::sagittal;
using Packet = foresight::Signals;
using Triple = std::array<double,3>;

struct Info {
    float edge_x{},edge_age{-1},section{},shortfall{},expected{},station{},deck{};
    int locked{},epoch{};
};

// One coordinate frame per leg. Segment endpoints include the asymmetric
// outer left rear capsule. No qpos or simulator geometry enters the loop.
struct Sole {
    std::array<Vec,3> joints{},axes{};
    std::array<Vec,7> rear{},front{};
    Triple jacobian(Vec p,Vec direction) const noexcept {
        Triple j{};
        for(int i=0;i<3;++i) j[i]=axes[i].cross(p-joints[i]).dot(direction);
        return j;
    }
    Sole(const std::array<double,6>& q,int side) noexcept {
        constexpr double mount=.17489998429394246;
        const double sign=side ? -1.:1.;
        Frame f;
        f.move(0,sign*.064452,-.1027);
        joints[0]=f.p; axes[0]=f.y;
        f.pitch(q[0]);
        f.move(0,sign*.052,-.030465);
        f.pitch(-mount); f.roll(q[1]);
        f.move(.025001,0,-.12412); f.yaw(q[2]);
        f.move(-.078273,sign*.0021489,-.17734);
        joints[1]=f.p; axes[1]=f.y;
        f.pitch(mount+q[3]);
        f.move(0,-sign*.000094445,-.30001);
        joints[2]=f.p; axes[2]=f.y;
        f.pitch(q[4]); f.move(0,0,-.017558); f.roll(q[5]);
        constexpr double tip[]{.1,.123,.13,.132,.13,.123,.1};
        constexpr double back[]{.05,-.044,-.052,-.054,-.052,-.044,.05};
        constexpr double lateral[]{-.026,-.018,-.010,0,.010,.018,.026};
        for(int k=0;k<7;++k) {
            const auto a=f.point(tip[k],lateral[k],-.025);
            // The outer rear endpoint of capsule 17 is offset only on the left.
            const auto b=f.point(back[k],side==0 && k==0?-.027:lateral[k],-.025);
            rear[k]=b;front[k]=a;
        }
    }
};

struct Section {
    double z{1.},u{},slope{};
    Vec center{};
    int capsule{-1};
};

// Minimize z(u)-sqrt(r^2-x(u)^2) over the part of each segment
// intersecting a plane perpendicular to the estimated direction of travel.
inline Section slice(const Sole& foot,Vec up,Vec forward,double edge) noexcept {
    constexpr double r=.010;
    Section out;
    for(int k=0;k<7;++k) {
        const auto a=foot.rear[k],d=foot.front[k]-a;
        const auto x=a.dot(forward)-edge,dx=d.dot(forward),dz=d.dot(up);
        if(std::min(x,x+dx)>r || std::max(x,x+dx)<-r)continue;
        double u=dz<0?1.:0.;
        if(std::abs(dx)>1.e-12){
            const double best=-r*dz*std::copysign(1.,dx)/std::hypot(dx,dz);
            u=std::clamp((best-x)/dx,0.,1.);
        }
        const auto p=a+d*u;
        const double rem=x+dx*u, h=std::sqrt(std::max(0.,r*r-rem*rem));
        const double z=p.dot(up)-h;
        if(z<out.z)out={z,u,std::clamp(-rem/std::max(.001,h),-.33,.33),p,k};
    }
    return out;
}

// The sensor packet is sampled every 20 ms. Propagate the filtered lip with
// commanded speed between samples. A later alert alone cannot unlock a lip.
class Terrain {
    double along_{},marker_{};
    int newer_{},since_{},age_{999};
    bool locked_{};
public:
    double left{},right{},deck{};
    int epoch{};
    void update(const Packet& x,bool sample) noexcept {
        const double travel=.002*std::clamp(double(x[42]),0.,1.2);
        along_+=travel;left-=travel;right-=travel;
        ++age_;++since_;
        if(!sample) return;
        // Height scan stores 0.72 m minus measured pelvis-to-hit distance.
        std::array<float,63> heights{};
        int n=0;
        for(int i=46;i<109;++i)
            if(x[i]>-.18f && x[i]<.18f)heights[n++]=x[i];
        if(n>=9) {
            std::sort(heights.begin(),heights.begin()+n);
            deck=double(heights[n/2])-.72;
        }
        const bool visible=n>=9 && x[109]<x[110] && x[109]>-.55f && x[110]<1.3f;
        if(!visible){newer_=0;return;}
        left=x[109];right=x[110];age_=0;
        if(!epoch)epoch=1;
        if(locked_ && since_>=220 && along_+right-marker_>.52 && right>.02) {
            if(++newer_>=2){++epoch;locked_=false;newer_=0;}
        }else newer_=0;
    }
    void latch() noexcept {marker_=along_+right;since_=newer_=0;locked_=true;}
    bool locked() const noexcept {return locked_;}
    int age() const noexcept {return 2*age_;}
    bool valid() const noexcept {return age_<=110 && deck<-.54 && deck>-.90;}
};

// Box-constrained least squares in joint increments. A single vector is
// shared across all cut planes and times, with a smooth scalar trajectory.
struct Cost {
    std::array<Triple,3> H{};
    Triple g{};
    void add(Triple j,double value,double weight) noexcept {
        for(int i=0;i<3;++i){
            g[i]+=weight*j[i]*value;
            for(int k=0;k<3;++k)H[i][k]+=weight*j[i]*j[k];
        }
    }
    Triple solve(Triple lo,Triple hi) const noexcept {
        Triple q{};
        for(int iter=0;iter<32;++iter)for(int i=0;i<3;++i){
            double v=g[i];
            for(int k=0;k<3;++k)if(i!=k)v-=H[i][k]*q[k];
            q[i]=std::clamp(v/(H[i][i]+.012),lo[i],hi[i]);
        }
        return q;
    }
};

class Planner {
    Terrain terrain_;
    int side_{-1},elapsed_{};
    double rise_{},goal_{},gain_{};
    Triple amplitude_{};
    Info snapshot_{};
    int plan(const Packet& x,int side,float eta,float bus,Info& info) noexcept {
        const Vec up{-x[39],-x[40],-x[41]};
        if(!terrain_.valid() || !(std::abs(up.dot(up)-1.)<.09 && up.z>.64 && eta>=40 && eta<=120))return 1;
        const double norm=std::hypot(up.z,up.y);
        const auto fw=Vec{0,up.z/norm,-up.y/norm}.cross(up);
        std::array<double,6> q{},other{};
        for(int j=0;j<6;++j){q[j]=x[6*side+j];other[j]=x[6*(1-side)+j];}
        const auto foot=arc::geometry(q,side,up),support=arc::geometry(other,1-side,up);
        const double h=foot.sole-support.sole;
        if(h<-.025)return 2;
        const double authority=std::clamp((h+.025)/.046,.15,1.);
        const double center=.001*eta;
        const auto predict=[&](double t){
            auto a=q;
            for(int j=0;j<6;++j)
                a[j]+=std::clamp((.001*x[111]+.70*t)*x[12+6*side+j],-.36,.36);
            return a;
        };
        const Sole mid(predict(center),side);
        const auto midfoot=(mid.front[3]+mid.rear[3])*.5;
        const double approach=midfoot.dot(fw)+center*x[42];
        // Most collisions concern the far wall. Prefer it on ambiguous scans.
        const double lip=std::abs(terrain_.left-approach)+.055<std::abs(terrain_.right-approach)
                         ?terrain_.left:terrain_.right;
        info.edge_x=lip;
        const double spread=std::min(.105,.063+.00023*terrain_.age());
        struct Sample {Triple jac{}; double weight{},target{};};
        std::array<Sample,15> samples{};
        int n=0;double total=0,minclear=1.,target_sum=0.;
        Cost cost;
        for(int time=-1;time<=1;time++){
            const double t=center+.016*time;
            const Sole future(predict(t),side);
            const double at=lip-x[42]*t;
            for(int offset=-2;offset<=2;++offset){
                auto cut=slice(future,up,fw,at+.5*spread*offset);
                if(cut.capsule<0)continue;
                const double clearance=cut.z-terrain_.deck;
                const double w=(time==0?1.:.62)*(1.-.19*std::abs(offset));
                // Robust margin against pose extrapolation and scan noise.
                const double target=authority*std::clamp(.012-clearance,.003,.021);
                auto j=future.jacobian(cut.center,up-fw*cut.slope);
                samples[n++]={j,w,target};
                if(clearance<minclear){minclear=clearance;info.station=cut.u;}
                total+=w;target_sum+=w*target;
            }
        }
        info.section=n;
        if(!n)return 3;
        info.shortfall=1000.*std::max(0.,-minclear);
        for(int k=0;k<n;++k) {
            const auto& s=samples[k];cost.add(s.jac,s.target,12.*s.weight/total);
        }
        goal_=target_sum/total;
        // Preserve forward placement, and avoid trading one end for the other.
        cost.add(mid.jacobian(midfoot,fw),0.,5.);
        for(auto p:{mid.front[3],mid.rear[3]})cost.add(mid.jacobian(p,up),.65*goal_,1.6);
        constexpr double cap[]{.035,.055,.043};
        constexpr double lower[]{-2.5307,-.087267,-.87267},upper[]{2.8798,2.8798,.5236};
        Triple lo{},hi{};
        for(int j=0;j<3;++j){
            const int axis=sagittal[j];
            const double ref=x[24+6*side+axis];
            lo[j]=std::clamp(lower[j]+.010-std::min(ref,q[axis]),-cap[j]*authority,0.);
            hi[j]=std::clamp(upper[j]-.010-std::max(ref,q[axis]),0.,cap[j]*authority);
        }
        amplitude_=cost.solve(lo,hi);
        gain_=0.;
        for(int k=0;k<n;++k)for(int j=0;j<3;++j)
            gain_+=samples[k].weight*samples[k].jac[j]*amplitude_[j]/total;
        info.expected=1000.*gain_;
        if(!(gain_>.00025))return 3;
        rise_=.001*std::clamp(double(eta-bus)-14.,50.,94.);
        side_=side;elapsed_=0;snapshot_=info;
        return 0;
    }
public:
    void reset() noexcept {*this=Planner{};}
    Motion step(const Packet& x,int hit,float eta,float bus,bool enabled,bool sample,bool lock,Info& info) noexcept {
        Motion m;
        for(auto v:x)if(!std::isfinite(v)){reset();return m;}
        if(!(bus>=0 && bus<=20) || hit< -1 || hit>1){reset();return m;}
        terrain_.update(x,sample);
        info.edge_age=terrain_.age();info.deck=terrain_.deck;
        info.epoch=terrain_.epoch;info.locked=lock && terrain_.locked();
        if(!enabled){side_=-1;return m;}
        if(side_>=0 && elapsed_*.002>=rise_+.148)side_=-1;
        if(hit>=0){
            m.rejected=side_>=0 ? 4 : info.locked ? 5 : plan(x,hit,eta,bus,info);
            if(!m.rejected && lock)terrain_.latch();
        }
        if(side_<0)return m;
        info.edge_x=snapshot_.edge_x;info.section=snapshot_.section;
        info.shortfall=snapshot_.shortfall;info.station=snapshot_.station;info.expected=snapshot_.expected;
        const double t=.002*elapsed_++;
        arc::Envelope e;
        if(t<rise_){m.stage=1;e=fifth(t,rise_);}
        else if(t<rise_+.024){m.stage=2;e={1.,0.,0.};}
        else{m.stage=3;e=fifth(t-rise_-.024,.124);e={1.-e.p,-e.v,-e.a};}
        m.side=side_;m.millis=t*1000;m.rise_ms=rise_*1000;
        m.achievable_mm=gain_*1000;m.requested_mm=goal_*1000;
        for(int j=0;j<3;++j){
            const int k=side_*6+sagittal[j];
            m.q[k]=amplitude_[j]*e.p;m.dq[k]=amplitude_[j]*e.v;m.ddq[k]=amplitude_[j]*e.a;
        }
        return m;
    }
};
} // namespace span
