#pragma once
#include "../tide_rt/drive.hpp"
#include "../tide_rt/sweep.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace tempo {

// Local inverse for the *incremental* trajectory. One call per 2 ms.
// A planned knot is known at dispatch. Receipt and motor torque are not.
class Drive {
    using Config=supermimic::G1RealtimeController::Config;
    using Joint=std::array<float,12>;
    using Input=std::array<float,116>;
    using Path=std::array<double,6>;
    using V=std::array<double,3>;
    using Matrix=std::array<V,3>;
    struct State { V p{},v{},motor{}; };
    struct Plant {
        Matrix inv{},gravity{};
        V k{},d{},limit{},alpha{},speed{};
    };
    static constexpr int axis[]{0,3,4};
    static constexpr double dt=.002;
    // Calibration excludes Tempo closed-loop routes. Phase, regularizer,
    // correction gain, authority, max correction, release lead (ms),
    // release ramp (ms), return phase and forecast cap weight.
    static constexpr double tuning[]{1.65,1.5,.5,.94,1.,2.,34.,1.8,1.};
    tide::Drive base_{};
    State state_{};
    std::array<V,32> history_{};
    V played_{};
    Joint applied_{};
    int head_{},side_{-1};
    double bus_{};

    static double dot(const V& a,const V& b) noexcept {
        return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    }
    static Matrix invert(const Matrix& m) noexcept {
        const double a=m[0][0],b=m[0][1],c=m[0][2],d=m[1][1],e=m[1][2],f=m[2][2];
        const double A=d*f-e*e,B=c*e-b*f,C=b*e-c*d,D=a*f-c*c,E=b*c-a*e,F=a*d-b*b;
        const double det=a*A+b*B+c*C;
        if(!(det>1e-10))return {};
        return {V{A/det,B/det,C/det},V{B/det,D/det,E/det},V{C/det,E/det,F/det}};
    }
    static void linearize(Plant& m,double knee) noexcept {
        const double s=std::clamp((knee-.2)*2.,0.,2.);
        const int i=s>1?1:0;
        const auto& table=arc::inverse_model::coefficients;
        const auto coefficient=[&](int j) {return std::lerp(table[i][j],table[i+1][j],s-i);};
        Matrix mass{};
        for(int j=0;j<3;++j)for(int k=0;k<3;++k){
            mass[j][k]=coefficient(3*j+k);
            m.gravity[j][k]=coefficient(9+3*j+k);
        }
        m.inv=invert(mass);
    }
    // Advance the local perturbation at the expected packet installation time.
    // The receiver already provides position feedback with zero velocity target.
    static void advance(const Plant& m,State& z,V& play,const V& q,const V& ff) noexcept {
        V rhs{};
        for(int i=0;i<3;++i) {
            play[i]=std::clamp(play[i],q[i]-.002,q[i]+.002);
            const double demand=m.k[i]*(play[i]-z.p[i])-m.d[i]*z.v[i]+ff[i];
            z.motor[i]+=m.alpha[i]*(std::clamp(demand,-m.limit[i],m.limit[i])-z.motor[i]);
            const double friction=.0025*m.limit[i]*(std::tanh((m.speed[i]+z.v[i])/.2)
                                                   -std::tanh(m.speed[i]/.2));
            rhs[i]=z.motor[i]-dot(m.gravity[i],z.p)-friction;
        }
        for(int i=0;i<3;++i) {
            z.v[i]+=dt*dot(m.inv[i],rhs);
            z.p[i]+=dt*z.v[i];
        }
    }
    // Tangent of the coupled motor/PD system for a short unit torque pulse.
    // Hold the play and friction offsets fixed for the local linear solve.
    static void pulse(const Plant& m,State& z,int axis_id,int n) noexcept {
        V rhs{};
        for(int i=0;i<3;++i) {
            const double u=i==axis_id && n<4 ? 1.:0.;
            z.motor[i]+=m.alpha[i]*(u-m.k[i]*z.p[i]-m.d[i]*z.v[i]-z.motor[i]);
            rhs[i]=z.motor[i]-dot(m.gravity[i],z.p);
        }
        for(int i=0;i<3;++i){
            z.v[i]+=dt*dot(m.inv[i],rhs);
            z.p[i]+=dt*z.v[i];
        }
    }
    static V request(const Path& path,double t,double rise,Joint* vel=nullptr,Joint* acc=nullptr,int b=0) noexcept {
        const auto f=tide::basis(t,rise);
        V y{};
        for(int i=0;i<3;++i) {
            y[i]=f[0].p*path[i]+f[1].p*path[i+3];
            if(vel)(*vel)[b+axis[i]]=float(f[0].v*path[i]+f[1].v*path[i+3]);
            if(acc)(*acc)[b+axis[i]]=float(f[0].a*path[i]+f[1].a*path[i+3]);
        }
        return y;
    }
    // Feasible effort at the current send time. The linear bound guarantees
    // that a normal release can reach zero before a skipped final packet.
    struct Bound { double lo{},hi{},scale{}; };
    static Bound bounds(double left_ms,double cap,double margin,double previous) noexcept {
        const double left=std::max(0.,left_ms-tuning[5]);
        const double u=std::clamp(left/tuning[6],0.,1.);
        // A smooth cap, rather than just moving an abrupt reset earlier.
        // Its maximum slope is 1.875 * cap / width (Nm/ms).
        const double envelope=u*u*u*(10.+u*(-15.+6.*u));
        const double r=std::clamp(left/14.,0.,1.);
        const double scale=r*r*(3.-2.*r);
        // Bound the last nonzero packet as well as the nominal reset.
        // 0.0004 Nm at 2 ms to release, 0.0256 Nm at 8 ms. The cubic
        // reaches 3.76 Nm with slope below 0.6 Nm per 2 ms.
        const double tail=.00005*left*left*left;
        const double limit=std::min({margin,tuning[3]*cap*envelope,.30*left,tail});
        // If permission or torque headroom is lost it overrides the slew.
        return {std::clamp(previous-.6,-limit,limit),std::clamp(previous+.6,-limit,limit),scale};
    }
public:
    void reset() noexcept {*this=Drive{};}

    Joint step(const Input& x,const Config& cfg,float bus,const Joint& q,const Joint& v,
               const Joint& a,bool enabled,const Path& path={},double rise_ms=0,double elapsed_ms=0) noexcept {
        if(!enabled || !(x[112]==1 && x[111]>=0 && x[111]<=20 && bus>=0 && bus<=20 &&
                       x[111]+bus<=32 && x[115]>=0 && x[115]+bus<60)) {reset();return {};}
        for(int j=0;j<12;++j)if(!(std::abs(q[j])<=.10f && std::abs(v[j])<=8 &&
            std::abs(a[j])<=1000 && std::isfinite(x[j]) && std::isfinite(x[12+j]) &&
            std::isfinite(x[24+j]) && cfg.kp[j]>0 && cfg.kd[j]>=0 && cfg.torque_limit[j]>0 &&
            std::isfinite(cfg.kp[j]+cfg.kd[j]+cfg.torque_limit[j]))) {reset();return {};}
        int side=-1;
        for(int b:{0,6})for(int j:axis)if(q[b+j]!=0 || v[b+j]!=0 || a[b+j]!=0){
            if(side>=0 && side!=b){reset();return {};}
            side=b;
        }
        if(side<0){reset();return {};}
        if(side!=side_ || bus_!=bus || (rise_ms>0 && elapsed_ms==0))reset();
        side_=side;
        bus_=bus;
        const auto prior=base_.step(x,cfg,bus,q,v,a,true);
        if(!bus || !rise_ms)return prior;
        const double t=.001*elapsed_ms,rise=.001*rise_ms;
        if(!(rise>=.049999 && rise<=.088001 && t>=0. && t<rise+.172)) {reset();return {};}
        const int b=side;
        const auto expected=request(path,t,rise);
        for(int i=0;i<3;++i)if(!(std::abs(path[i])<=.055001 &&
                 std::abs(path[i+3])<=.055001 && std::abs(path[i+3]-path[i])<=.018001 &&
                 std::abs(expected[i]-q[b+axis[i]])<1e-5)) {reset();return {};}
        Plant model;
        // Policy-source age x[115] gates expiry only. Incremental feedback
        // arrives after sensor transit plus our declared installation delay.
        const double age=x[111]+bus;
        const int past=(head_+32-int(.5*age+.5))%32;
        linearize(model,x[b+3]+.001*age*x[b+15]);
        V margin{};
        for(int i=0;i<3;++i){
            const int j=b+axis[i];
            const double k=model.k[i]=cfg.kp[j],d=model.d[i]=cfg.kd[j];
            const double limit=model.limit[i]=cfg.torque_limit[j];
            const double now=k*(double(x[j+24])-x[j]+q[j])-d*x[12+j];
            const double later=now-k*.001*age*x[12+j];
            const double load=std::min(1.,std::max(std::abs(now),std::abs(later))/limit);
            model.alpha[i]=-std::expm1(-2./(4.*(1.+.28*load)));
            model.speed[i]=x[12+j]-history_[past][i];
            margin[i]=std::max(0.,(.90-load)*limit);
        }
        // Regularized least squares in milliradians and Nm. Forecast a fresh
        // copy of the original feedforward using only the current plan and
        // the latest available sensor packet. No future measurement is read.
        State nominal=state_;
        V played=played_,rhs{},prev{applied_[b],applied_[b+3],applied_[b+4]},center{};
        auto baseline=base_;
        std::array<State,3> jac{};
        Matrix h{};
        for(int i=0;i<3;++i)h[i][i]=tuning[1]*tuning[1];
        // Phase preference for this tracking objective, never a replacement
        // for the physical transport or the trajectory planner's timing.
        const double phase=std::clamp((t-rise-.024)/.024,0.,1.);
        const double lead=.001*bus*std::lerp(tuning[0],tuning[7],phase);
        for(int n=0;n<15;++n){
            const double at=t+n*dt;
            Joint pv{},pa{},target{};
            const V p=request(path,at,rise,&pv,&pa,b);
            for(int i=0;i<3;++i)target[b+axis[i]]=float(p[i]);
            const auto feed=n?baseline.step(x,cfg,bus,target,pv,pa,at<rise+.172):prior;
            // Forecast the admitted baseline, including the release interval.
            V effort{};
            for(int i=0;i<3;++i){
                const double cap=std::min(4.,.06*model.limit[i]);
                const auto box=bounds(1000.*(rise+.172-at),cap,margin[i],prev[i]);
                const double raw=feed[b+axis[i]];
                prev[i]=std::clamp(box.scale*raw,box.lo,box.hi);
                effort[i]=std::lerp(raw,prev[i],tuning[8]);
                if(!n)center[i]=effort[i];
            }
            advance(model,nominal,played,p,effort);
            for(int j=0;j<3;++j)pulse(model,jac[j],j,n);
            if(n!=6 && n!=10 && n!=14)continue;
            const V goal=request(path,at+dt+lead,rise);
            for(int i=0;i<3;++i){
                const double miss=1000.*(goal[i]-nominal.p[i]);
                for(int j=0;j<3;++j){
                    const double g=1000.*jac[j].p[i];
                    rhs[j]+=miss*g;
                    for(int k=0;k<3;++k)
                        h[j][k]+=g*1000.*jac[k].p[i];
                }
            }
        }
        // Projected coordinate descent keeps each proposed torque in the
        // admissible interval while accounting for hip/knee/ankle coupling.
        V bias{},lo{},hi{};
        for(int i=0;i<3;++i){
            const int j=b+axis[i];
            const double cap=std::min(4.,.06*model.limit[i]);
            const auto box=bounds(rise_ms+172.-elapsed_ms,cap,margin[i],applied_[j]);
            const double range=std::min(tuning[4],.5*cap)*box.scale;
            lo[i]=std::clamp(center[i]-range,box.lo,box.hi)-center[i];
            hi[i]=std::clamp(center[i]+range,box.lo,box.hi)-center[i];
            rhs[i]*=tuning[2];
        }
        for(int sweep=0;sweep<4;++sweep)
            for(int i=0;i<3;++i)
                bias[i]=std::clamp(bias[i]+(rhs[i]-dot(h[i],bias))/h[i][i],lo[i],hi[i]);
        for(int i=0;i<3;++i)
            applied_[b+axis[i]]=float(center[i]+bias[i]);
        advance(model,state_,played_,{q[b],q[b+3],q[b+4]},
                {applied_[b],applied_[b+3],applied_[b+4]});
        head_=(head_+1)%32;
        history_[head_]=state_.v;
        return applied_;
    }
};

} // namespace tempo
