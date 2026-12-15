#pragma once

#include "../foresight_rt/signals.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace arc {
using Curve = std::array<float,12>;
constexpr std::array<int,3> sagittal{0,3,4};

struct Vec {
    double x{}, y{}, z{};
    Vec operator+(Vec b) const noexcept { return {x+b.x,y+b.y,z+b.z}; }
    Vec operator-(Vec b) const noexcept { return {x-b.x,y-b.y,z-b.z}; }
    Vec operator*(double a) const noexcept { return {x*a,y*a,z*a}; }
    double dot(Vec b) const noexcept { return x*b.x+y*b.y+z*b.z; }
    Vec cross(Vec b) const noexcept { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
};
struct Frame {
    Vec x{1,0,0}, y{0,1,0}, z{0,0,1}, p{};
    Vec point(double a,double b,double c) const noexcept { return p+x*a+y*b+z*c; }
    void move(double a,double b,double c) noexcept { p=point(a,b,c); }
    static void turn(Vec& u,Vec& v,double angle) noexcept {
        const auto old=u;
        const auto c=std::cos(angle),s=std::sin(angle);
        u=u*c+v*s; v=v*c-old*s;
    }
    void pitch(double a) noexcept { turn(z,x,a); }
    void roll(double a) noexcept { turn(y,z,a); }
    void yaw(double a) noexcept { turn(x,y,a); }
};
struct Foot {
    double toe{1},sole{1};
    Vec point{};
    std::array<Vec,3> jac{};
};

// World vertical is reconstructed from gravity. Positions are pelvis-relative.
// The minimum of the seven forward capsule ends is the point tracked by IK.
inline Foot geometry(const std::array<double,6>& q,int side,Vec up) noexcept {
    constexpr double mount=.17489998429394246;
    const double sign=side ? -1.:1.;
    Frame f;
    std::array<Vec,3> joints,axes;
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
    constexpr double front[]{.1,.123,.13,.132,.13,.123,.1};
    constexpr double back[]{.05,-.044,-.052,-.054,-.052,-.044,.05};
    constexpr double lateral[]{-.026,-.018,-.010,0,.010,.018,.026};
    Foot out;
    for(int k=0;k<7;++k) {
        const auto a=f.point(front[k],lateral[k],-.025);
        // The outer rear endpoint of capsule 17 is offset only on the left.
        const auto b=f.point(back[k],side==0 && k==0?-.027:lateral[k],-.025);
        const double h=a.dot(up)-.010;
        if (h<out.toe) {out.toe=h;out.point=a;}
        out.sole=std::min({out.sole,h,b.dot(up)-.010});
    }
    for(int j=0;j<3;++j) out.jac[j]=axes[j].cross(out.point-joints[j]);
    return out;
}

struct Envelope {double p{},v{},a{};};
inline Envelope fifth(double t,double duration) noexcept {
    const auto u=std::clamp(t/duration,0.,1.);
    return {u*u*u*(10.+u*(-15.+6.*u)),
        30.*u*u*(1.-u)*(1.-u)/duration,
        60.*u*(1.-u)*(1.-2.*u)/(duration*duration)};
}

struct Motion {
    Curve q{},dq{},ddq{};
    int side{-1}, stage{}, rejected{};
    float requested_mm{},achievable_mm{},rise_ms{},millis{};
};

class Swing {
    int side_{-1},tick_{};
    double rise_{},requested_{},achievable_{};
    std::array<double,3> amplitude_{};

    int plan(const foresight::Signals& x,int side,float eta,float transport) noexcept {
        const Vec up{-x[39],-x[40],-x[41]};
        if (!(std::abs(up.dot(up)-1.)<.09 && up.z>.64 && eta>=40 && eta<=120)) return 1;
        const double norm=std::hypot(up.z,up.y);
        const Vec forward=Vec{0,up.z/norm,-up.y/norm}.cross(up);
        std::array<double,6> leg{},other{},ahead{};
        const double look=.001*(x[111]+std::min(50.f,.5f*eta));
        for(int j=0;j<6;++j) {
            const int i=side*6+j;
            leg[j]=x[i]; other[j]=x[(1-side)*6+j];
            ahead[j]=leg[j]+std::clamp(look*x[i+12],-.22,.22);
        }
        const auto foot=geometry(leg,side,up);
        const auto support=geometry(other,1-side,up);
        const double height=foot.sole-support.sole;
        if (height<-.025) return 2;
        // A height difference is a kinematic proxy, not measured force.
        const auto dest=geometry(ahead,side,up);
        const double authority=std::clamp((height+.025)/.047,.15,1.);
        const double z=authority*std::clamp(.013-.08*std::max(0.,height),.007,.013);
        // Damped least squares J^T (J J^T + lambda^2 I)^-1 [0,dz].
        // Preserve the predicted forward coordinate and shorten the leg.
        std::array<double,3> a{},b{};
        double xx=.035*.035,xz=0,zz=xx;
        for(int j=0;j<3;++j) {
            a[j]=dest.jac[j].dot(forward); b[j]=dest.jac[j].dot(up);
            xx+=a[j]*a[j]; xz+=a[j]*b[j]; zz+=b[j]*b[j];
        }
        const double det=xx*zz-xz*xz;
        if (!(det>1.e-9)) return 3;
        constexpr double caps[]{.026,.04,.03};
        constexpr double lo[]{-2.5307,-.087267,-.87267},hi[]{2.8798,2.8798,.5236};
        double scale=1.;
        for(int j=0;j<3;++j) {
            const double delta=z*(xx*b[j]-xz*a[j])/det;
            const int k=sagittal[j];
            const double ref=x[24+6*side+k];
            const double room=delta>0 ? hi[j]-std::max(ref,leg[k]) : std::min(ref,leg[k])-lo[j];
            const double limit=std::max(0.,std::min(room-.01,caps[j]));
            scale=std::min(scale,limit/std::max(std::abs(delta),1.e-9));
            amplitude_[j]=delta;
        }
        for(int j=0;j<3;++j) {
            amplitude_[j]*=scale;
            ahead[sagittal[j]]+=amplitude_[j];
        }
        achievable_=geometry(ahead,side,up).toe-dest.toe;
        if (!(achievable_>.00025)) return 3;
        requested_=z;
        rise_=.001*std::clamp(double(eta-transport)-12.,44.,96.);
        side_=side;tick_=0;
        return 0;
    }
public:
    void reset() noexcept {*this=Swing{};}
    Motion step(const foresight::Signals& x,int hit,float eta,float transport,bool enabled) noexcept {
        Motion m;
        if (!enabled || hit< -1 || hit>1 || !(transport>=0 && transport<=20)) { reset();return m; }
        for(float v:x) if(!std::isfinite(v)) {reset();return m;}
        if (side_>=0 && tick_*.002>=rise_+.100) reset();
        if (hit>=0) m.rejected=side_>=0 ? 4 : plan(x,hit,eta,transport);
        if (side_<0) return m;
        const double t=.002*tick_++;
        Envelope e;
        if (t<rise_) {e=fifth(t,rise_);m.stage=1;}
        else if (t<rise_+.012) {e={1,0,0};m.stage=2;}
        else {e=fifth(t-rise_-.012,.088);e={1-e.p,-e.v,-e.a};m.stage=3;}
        m.side=side_;m.rise_ms=1000*rise_;m.millis=t*1000;
        m.requested_mm=requested_*1000;m.achievable_mm=achievable_*1000;
        for(int j=0;j<3;++j) {
            const int k=6*side_+sagittal[j];
            m.q[k]=amplitude_[j]*e.p; m.dq[k]=amplitude_[j]*e.v; m.ddq[k]=amplitude_[j]*e.a;
        }
        return m;
    }
};
} // namespace arc
