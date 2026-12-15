#pragma once
#include "../span_rt/planner.hpp"
#include "../span_future/predict.hpp"
#include "vertical.hpp"

namespace tide {
using span::Vec;
using span::Packet;
using span::Triple;
using span::Sole;
using span::Motion;
using span::Info;
using span::sagittal;

// A knot is relative to the estimated deck height and to the moving lip.
// The interval hull of the two segments contains the linearly swept capsule
// centerline at every time in between. Its lower boundary in (x,z) consists
// of edges joining pairs of the four vertices. Check all six pairs, including
// the diagonals, so no hull sorting or numerical orientation test is needed.
struct Vertex {
    double x{},z{},u{},t{};
    Triple dx{},dz{};
};
struct Witness {
    double clearance{1.},u{},t{};
    Triple jac{};
    int capsule{-1};
};
inline void segment(const Vertex& a,const Vertex& b,double spread,int k,Witness& w) noexcept {
    constexpr double radius=.010;
    if(std::min(a.x,b.x)>spread+radius || std::max(a.x,b.x)<-spread-radius)return;
    const double dx=b.x-a.x,dz=b.z-a.z;
    double f=dz<0?1.:0.;
    if(std::abs(dx)>1.e-13){
        // Minimize z(f)-sqrt(r^2-distance(x(f),[-s,s])^2).
        const double best=-radius*dz*std::copysign(1.,dx)/std::hypot(dx,dz);
        const double x=best+std::copysign(spread,best);
        f=std::clamp((x-a.x)/dx,0.,1.);
    }
    const double x=a.x+dx*f;
    const double rem=x-std::clamp(x,-spread,spread);
    const double h=std::sqrt(std::max(0.,radius*radius-rem*rem));
    const double z=a.z+dz*f-h;
    if(z>=w.clearance)return;
    w.clearance=z; w.u=std::lerp(a.u,b.u,f);w.t=std::lerp(a.t,b.t,f);w.capsule=k;
    // Regularize only the IK gradient at tangencies, never the height.
    const double slope=std::clamp(rem/std::max(h,.001),-.33,.33);
    for(int j=0;j<3;j++)
        w.jac[j]=std::lerp(a.dz[j],b.dz[j],f)+slope*std::lerp(a.dx[j],b.dx[j],f);
}
struct Knot {
    std::array<Vertex,14> v{};
    Knot(const Sole& foot,Vec up,Vec fw,double edge,double deck,double t) noexcept {
        for(int i=0;i<14;i++){
            auto p=i%2?foot.front[i/2]:foot.rear[i/2];
            v[i]={p.dot(fw)-edge,p.dot(up)-deck,double(i%2),t,
                  foot.jacobian(p,fw),foot.jacobian(p,up)};
        }
    }
};
inline Witness sweep(const Knot& a,const Knot& b,double half) noexcept {
    Witness w;
    for(int k=0;k<7;k++){
        const Vertex* p[]={&a.v[2*k],&a.v[2*k+1],&b.v[2*k],&b.v[2*k+1]};
        for(int i=0;i<3;i++)for(int j=i+1;j<4;j++)segment(*p[i],*p[j],half,k,w);
    }
    return w;
}

// The same analytic C2 basis is used in the optimization and at dispatch.
// Local PD still acts on targets after the outbound delay.
using JointPath=std::array<double,6>;
using Basis=std::array<arc::Envelope,2>;
inline Basis basis(double t,double rise) noexcept {
    if(t<=0)return {};
    if(t<rise)return {arc::fifth(t,rise),arc::Envelope{}};
    if(t<rise+.048){
        auto v=arc::fifth(t-rise,.048);
        return {arc::Envelope{1.-v.p,-v.v,-v.a},v};
    }
    auto v=arc::fifth(t-rise-.048,.124);
    return {arc::Envelope{},arc::Envelope{1.-v.p,-v.v,-v.a}};
}
struct Fit {
    std::array<JointPath,6> H{};
    JointPath g{};
    void add(const Triple& j,double a,double b,double target,double weight) noexcept {
        JointPath x{};
        for(int k=0;k<3;k++){x[k]=a*j[k];x[k+3]=b*j[k];}
        for(int k=0;k<6;k++){
            g[k]+=weight*x[k]*target;
            for(int i=0;i<6;i++)H[k][i]+=weight*x[k]*x[i];
        }
    }
    // Projected gradient, simultaneous updates. Project each (early,late)
    // pair onto a box intersected with a diagonal slew strip.
    JointPath solve(Triple lo,Triple hi) const noexcept {
        JointPath x{};
        constexpr double ridge=.010, rate=.018, smooth=.018;
        double norm=ridge+2*smooth;
        for(const auto& row:H){
            double sum=ridge+2*smooth;
            for(double a:row)sum+=std::abs(a);
            norm=std::max(norm,sum);
        }
        for(int it=0;it<72;it++){
            JointPath next{};
            for(int k=0;k<6;k++){
                double v=g[k]-ridge*x[k]-smooth*(x[k]-x[(k+3)%6]);
                for(int j=0;j<6;j++)v-=H[k][j]*x[j];
                next[k]=x[k]+v/norm;
            }
            for(int k=0;k<3;k++){
                const double a=next[k],b=next[k+3];
                double l=std::clamp(a,lo[k],hi[k]),r=std::clamp(b,lo[k],hi[k]);
                if(std::abs(l-r)>rate){
                    const double center=std::clamp(.5*(a+b),lo[k]+.5*rate,hi[k]-.5*rate);
                    l=center+std::copysign(.5*rate,a-b);
                    r=2.*center-l;
                }
                x[k]=l;x[k+3]=r;
            }
        }
        return x;
    }
};

struct Trace {
    float dz{},old_dz{},bound{},second{};
    int segments{};
};
class Planner {
    span::Terrain terrain_;
    double rise_{},goal_{},gain_{};
    int side_{-1},ticks_{};
    JointPath path_{};
    Info active_{};

    int solve(const Packet& x,int side,float eta,float bus,Info& info,Trace& tr,
              const Vertical& z,bool dynamic,bool floor_enabled) noexcept {
        const Vec up{-x[39],-x[40],-x[41]};
        if(!terrain_.valid() || !(std::abs(up.dot(up)-1.)<.09 && up.z>.64 && eta>=40 && eta<=120))return 1;
        const double norm=std::hypot(up.z,up.y);
        const auto fw=Vec{0,up.z/norm,-up.y/norm}.cross(up);
        std::array<double,6> q{},other{};
        for(int j=0;j<6;j++){q[j]=x[6*side+j];other[j]=x[6*(1-side)+j];}
        const double h=arc::geometry(q,side,up).sole-arc::geometry(other,1-side,up).sole;
        if(h<-.025)return 2;
        const double authority=std::clamp((h+.025)/.046,.15,1.);
        const double center=.001*eta;
        const auto pose=[&](double t){
            auto a=q;
            const auto y=span::future::predict(x,t);
            for(int j=0;j<6;j++)a[j]+=y[6*side+j];
            return Sole(a,side);
        };
        const auto mid=pose(center);
        const auto midfoot=(mid.front[3]+mid.rear[3])*.5;
        const double approach=midfoot.dot(fw)+center*x[42];
        const double lip=std::abs(terrain_.left-approach)+.055<std::abs(terrain_.right-approach)
            ?terrain_.left:terrain_.right;
        info.edge_x=lip;
        const double spread=std::min(.105,.063+.00023*terrain_.age());
        const auto knot=[&](double t){
            // A descending pelvis moves the deck UP in the local frame.
            const double deck=terrain_.deck-(dynamic?z.predict(t):0.);
            return Knot(pose(t),up,fw,lip-x[42]*t,deck,t);
        };
        rise_=.001*std::clamp(double(eta-bus)-24.,50.,88.);
        auto left=knot(center-.016);
        std::array<Witness,8> cuts{};
        int n=0;
        double minclear=1.;
        for(int i=1;i<=8;i++){
            const auto right=knot(center-.016+.004*i);
            auto w=sweep(left,right,spread);
            if(w.capsule>=0){
                cuts[n++]=w;
                if(w.clearance<minclear){minclear=w.clearance;info.station=w.u;}
            }
            left=right;
        }
        tr.segments=n;info.section=n;
        if(!n)return 3;
        tr.bound=1000.*minclear;
        info.shortfall=1000.*std::max(0.,-minclear);
        Fit fit;
        goal_=0.;
        // Use an alarm-conditioned floor only in proportion to the predicted
        // descent. Keep it small on ascent, maintain the original 21 mm cap.
        for(int i=0;i<n;i++){
            const auto& w=cuts[i];
            const double drop=floor_enabled && dynamic?std::max(0.,-z.predict(w.t)):0.;
            const double floor=.003+std::min(.009,.40*drop);
            const double req=authority*std::clamp(.012-w.clearance,floor,.021);
            const auto f=basis(w.t-.001*bus,rise_);
            fit.add(w.jac,f[0].p,f[1].p,req,16./n);
            goal_+=req/n;
        }
        for(int i=0;i<2;i++){
            fit.add(mid.jacobian(midfoot,fw),1-i,i,0.,1.8);
            for(auto p:{mid.front[3],mid.rear[3]})
                fit.add(mid.jacobian(p,up),1-i,i,.65*goal_,.75);
        }
        constexpr double cap[]{.035,.055,.043};
        constexpr double lower[]{-2.5307,-.087267,-.87267},upper[]{2.8798,2.8798,.5236};
        Triple lo{},hi{};
        for(int j=0;j<3;j++){
            const int k=sagittal[j];
            const double ref=x[24+6*side+k];
            lo[j]=std::clamp(lower[j]+.010-std::min(ref,q[k]),-cap[j]*authority,0.);
            hi[j]=std::clamp(upper[j]-.010-std::max(ref,q[k]),0.,cap[j]*authority);
        }
        path_=fit.solve(lo,hi);
        gain_=0.;
        for(int i=0;i<n;i++){
            const auto& w=cuts[i];
            const auto f=basis(w.t-.001*bus,rise_);
            for(int j=0;j<3;j++)
                gain_+=w.jac[j]*(path_[j]*f[0].p+path_[j+3]*f[1].p)/n;
        }
        for(int j=0;j<3;j++)tr.second=std::max(tr.second,float(std::abs(path_[j]-path_[j+3])));
        info.expected=1000.*gain_;
        if(!(gain_>.00025))return 3;
        side_=side;ticks_=0;active_=info;
        return 0;
    }
public:
    void reset() noexcept {*this=Planner{};}
    Motion step(const Packet& x,int hit,float eta,float bus,bool enabled,bool sample,
                Info& info,Trace& tr,const Vertical& z,bool dynamic,bool floor_enabled) noexcept {
        Motion m;
        for(float a:x)if(!std::isfinite(a)){reset();return m;}
        if(!(bus>=0 && bus<=20) || hit< -1 || hit>1){reset();return m;}
        terrain_.update(x,sample);
        info.edge_age=terrain_.age();info.deck=terrain_.deck;
        info.epoch=terrain_.epoch;info.locked=terrain_.locked();
        if(!enabled){side_=-1;return m;}
        if(side_>=0 && ticks_*.002>=rise_+.172)side_=-1;
        if(hit>=0){
            m.rejected=side_>=0 ? 4 : info.locked ? 5 : solve(x,hit,eta,bus,info,tr,z,dynamic,floor_enabled);
            if(!m.rejected)terrain_.latch();
        }
        if(side_<0)return m;
        info.edge_x=active_.edge_x;info.section=active_.section;
        info.shortfall=active_.shortfall;info.station=active_.station;info.expected=active_.expected;
        const double t=.002*ticks_++;
        const auto f=basis(t,rise_);
        m.stage=t<rise_?1:t<rise_+.048?2:3;
        m.side=side_;m.millis=t*1000;m.rise_ms=rise_*1000;
        m.achievable_mm=gain_*1000;m.requested_mm=goal_*1000;
        for(int j=0;j<3;j++){
            const int k=side_*6+sagittal[j];
            m.q[k]=path_[j]*f[0].p+path_[j+3]*f[1].p;
            m.dq[k]=path_[j]*f[0].v+path_[j+3]*f[1].v;
            m.ddq[k]=path_[j]*f[0].a+path_[j+3]*f[1].a;
        }
        return m;
    }
};
} // namespace tide
