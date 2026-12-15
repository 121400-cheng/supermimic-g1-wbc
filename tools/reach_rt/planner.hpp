#pragma once
#include "response.hpp"
#include "history.hpp"
#include "../tide_pose/predict.hpp"

namespace reach {
using tide::Vec;
using tide::Sole;
using tide::Triple;
using tide::JointPath;
using tide::Packet;
using tide::Motion;
using tide::Info;
using tide::Knot;
using tide::Witness;
using tide::Fit;
using tide::basis;
using tide::sagittal;
struct Trace : tide::Trace {
    float chosen{},model{},seed{},fore{},target{},stance{},waist{},support{},change{};
    int choice{-1};
};
struct Options {bool optimize{},advance{},place{},coordinate{};};

// Seven displacement knots share a single network evaluation. Continue the
// terminal secant for a bounded interval only for the early warning branch.
class Forecast {
    std::array<double,84> raw_;
    const tide::History& z_;
    bool extend_;
public:
    Forecast(const tide::History& z,bool early) noexcept :z_(z),extend_(early) {
        using namespace tide::pose;
        raw_=layer(layer(layer(z.input,w0,b0),w1,b1),w2,b2);
    }
    double dz(double t) const noexcept {
        const double dt=extend_?std::clamp(t-.136,0.,.040):0.;
        const double velocity=std::clamp((z_.predict(.136)-z_.predict(.120))/.016,-.65,.65);
        return std::clamp(z_.predict(t)+dt*velocity,-.090,.090);
    }
    double q(int axis,double seconds) const noexcept {
        using tide::pose::knots;
        const double t=std::clamp(1000.*seconds,knots[0],knots[6]);
        int k=1;while(k<6 && knots[k]<t)++k;
        const auto value=[&](int h){return std::clamp(raw_[12*h+axis]*knots[h]*.01,-.60,.60);};
        const double a=value(k-1),b=value(k);
        const auto dq=std::lerp(a,b,(t-knots[k-1])/(knots[k]-knots[k-1]));
        if(!extend_ || seconds<=.136)return dq;
        return std::clamp(dq+std::min(seconds-.136,.040)*std::clamp((b-a)/.016,-4.,4.),-.60,.60);
    }
};

inline double dot(const Triple& u,const Triple& v) noexcept {
    return u[0]*v[0]+u[1]*v[1]+u[2]*v[2];
}
struct Choice {
    double cost{1e12},gain{},fore{},rise{};
    JointPath path{};
    int index{-1};
};

// Compare candidates through the local plant. The clearance gradients are
// evaluated at the same physical times and cuts as the nominal swept plan.
// Common constraints are checked again downstream against the live command.
inline Choice select(const JointPath& initial,Triple lo,Triple hi,
                     const std::array<Witness,8>& cuts,int n,
                     double knee,double bus,double rise,double center,double requested,
                     Triple forward,double goal_x,bool placement,Trace& info) noexcept {
    Choice best;
    int index=0;
    const auto evaluate=[&](JointPath path,double duration){
        const int id=index++;
        const Response response(knee,bus,duration,path);
        if(!response.valid())return;
        double gain=0.,cost=0.;
        for(int i=0;i<n;i++){
            const auto& w=cuts[i];
            const double achieved=dot(w.jac,response.at(w.t));
            gain+=achieved/n;
            const double miss=std::max(0.,requested-achieved);
            cost+=(miss*miss+.25*std::pow(std::max(0.,-w.clearance-achieved),2))/n;
        }
        // An extra criterion on the late peak discourages retraction during
        // landing and targets a forward displacement on the far lip.
        const double dx=dot(forward,response.at(center+.022));
        const double leave=dot(forward,response.at(center+.056));
        cost+=(placement?.76:.21)*std::pow(dx-goal_x,2)+.12*std::pow(leave-.55*goal_x,2);
        for(int i=0;i<6;i++)cost+=.00065*path[i]*path[i];
        if(id==0)info.seed=1000.*gain;
        if(cost<best.cost)best={cost,gain,dx,duration,path,id};
    };
    evaluate(initial,rise);
    const double fast=std::max(.050,rise-.016);
    for(double v:{fast,std::min(.088,rise+.014)})if(std::abs(v-rise)>.0001)evaluate(initial,v);
    // Solve small, coupled two-knot alternatives at the same bounds. Positive
    // shifts advance the ankle at the projected landing time, never teleport it.
    for(int pattern=0;pattern<(placement?4:2);pattern++){
        Fit alt;
        for(int i=0;i<n;i++){
            const auto& w=cuts[i];
            const auto a=basis(w.t-.001*bus-.012,fast);
            alt.add(w.jac,a[0].p,a[1].p,requested*(pattern%2?1.:1.3),14./n);
        }
        const double desired=pattern>=2?goal_x:0.;
        alt.add(forward,1.,0.,.4*desired,pattern%2?2.:.6);
        alt.add(forward,0.,1.,desired,pattern>=2?9.:2.);
        const auto y=alt.solve(lo,hi);
        evaluate(y,fast);
        if(fast+.006<rise)evaluate(y,rise);
    }
    info.choice=best.index;info.model=1000.*best.gain;info.fore=1000.*best.fore;info.target=1000.*goal_x;
    for(int i=0;i<6;i++)info.change=std::max(info.change,float(std::abs(best.path[i]-initial[i])));
    return best;
}
class Planner {
    span::Terrain terrain_;
    double rise_{},goal_{},gain_{};
    int side_{-1},ticks_{};
    JointPath path_{};
    Info active_{};

    int solve(const Packet& x,int side,float eta,float bus,Info& info,Trace& tr,
              const tide::History& z,Options mode) noexcept {
        const Vec up{-x[39],-x[40],-x[41]};
        if(!terrain_.valid() || !(std::abs(up.dot(up)-1.)<.09 && up.z>.64 && eta>=40 && eta<=(mode.advance?160:120)))return 1;
        const double norm=std::hypot(up.z,up.y);
        const auto fw=Vec{0,up.z/norm,-up.y/norm}.cross(up);
        std::array<double,6> q{},other{};
        for(int j=0;j<6;j++){q[j]=x[6*side+j];other[j]=x[6*(1-side)+j];}
        const double h=arc::geometry(q,side,up).sole-arc::geometry(other,1-side,up).sole;
        if(h<-.025)return 2;
        const double authority=std::clamp((h+.025)/.046,.15,1.);
        const double center=.001*eta;
        const Forecast forecast(z,eta>120);
        const auto pose=[&](double t){
            auto a=q;
            for(int j=0;j<6;j++)a[j]+=forecast.q(6*side+j,t);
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
            const double deck=terrain_.deck-forecast.dz(t);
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
            const double drop=std::max(0.,-forecast.dz(w.t));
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
        if(mode.optimize){
            // Require measurable reach to the far bank, cap commanded progress
            // at 18 mm. Offset is transient and vanishes after the return.
            const double rear=mid.rear[3].dot(fw)+center*x[42];
            const double dx=mode.place && lip==terrain_.right?
                std::clamp(lip+.018-rear,0.,.018)*authority:0.;
            const auto best=select(path_,lo,hi,cuts,n,q[3],bus,rise_,center,goal_,
                                   mid.jacobian(midfoot,fw),dx,mode.place,tr);
            if(best.index<0)return 3;
            path_=best.path;rise_=best.rise;
        }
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
                Info& info,Trace& tr,const tide::History& z,Options mode) noexcept {
        Motion m;
        for(float a:x)if(!std::isfinite(a)){reset();return m;}
        if(!(bus>=0 && bus<=20) || hit< -1 || hit>1){reset();return m;}
        terrain_.update(x,sample);
        info.edge_age=terrain_.age();info.deck=terrain_.deck;
        info.epoch=terrain_.epoch;info.locked=terrain_.locked();
        if(!enabled){side_=-1;return m;}
        if(side_>=0 && ticks_*.002>=rise_+.172)side_=-1;
        if(hit>=0){
            m.rejected=side_>=0 ? 4 : info.locked ? 5 : solve(x,hit,eta,bus,info,tr,z,mode);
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
} // namespace reach
