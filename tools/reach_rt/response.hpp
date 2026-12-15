#pragma once
#include "../tide_rt/sweep.hpp"
#include "../tide_rt/drive.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace reach {

// Local incremental response about a fixed nominal posture. One instance per
// candidate path. Queries share a lazy cache and belong to one planning thread.
// Bus uses the firmware's milliseconds; rise and query times use seconds.
class Response {
public:
    using Angles=std::array<double,3>;
    using Path=std::array<double,6>;
private:
    using Config=supermimic::G1RealtimeController::Config;
    using Matrix=std::array<Angles,3>;
    static constexpr double dt=.002;
    static constexpr int axis[]{0,3,4};
    // Historical G1 sagittal gains and actuator ratings, physical joint order.
    static constexpr double kp[]{40.1792386345,99.0984277767,28.5012461957};
    static constexpr double kd[]{2.5578897754,6.3088018535,1.8144456866};
    static constexpr double limit[]{88.,139.,50.};
    static constexpr Config config() noexcept {
        Config c{};
        c.kp.fill(1.f); c.torque_limit.fill(1.f);
        for(int i=0;i<3;++i) {
            c.kp[axis[i]]=float(kp[i]); c.kd[axis[i]]=float(kd[i]);
            c.torque_limit[axis[i]]=float(limit[i]);
        }
        return c;
    }
    double knee_{},bus_{},rise_{};
    Angles first_{},second_{};
    Matrix inverse_{},gravity_{};
    bool valid_{};
    mutable std::array<Angles,251> pos_{};
    mutable std::array<Angles,16> vel_{};
    mutable int tick_{};
    mutable Angles motor_{},play_{};
    mutable tide::Drive drive_{};

    void linearize() noexcept {
        const auto& m=arc::inverse_model::coefficients;
        const double s=std::clamp((knee_-.2)*2.,0.,2.);
        const int i=s>1. ? 1:0;
        const auto coeff=[&](int j) {
            return m[i][j]+(s-i)*(m[i+1][j]-m[i][j]);
        };
        for(int j=0;j<3;++j)
            for(int k=0;k<3;++k) gravity_[j][k]=coeff(9+3*j+k);
        // Invert the interpolated symmetric constrained mass, not each diagonal.
        const double a=coeff(0),b=coeff(1),c=coeff(2),d=coeff(4),e=coeff(5),f=coeff(8);
        const double A=d*f-e*e,B=c*e-b*f,C=b*e-c*d,D=a*f-c*c,E=b*c-a*e,F=a*d-b*b;
        const double det=a*A+b*B+c*C;
        if(!(det>1.e-9)) return;
        inverse_={Angles{A,B,C},Angles{B,D,E},Angles{C,E,F}};
        for(auto& row:inverse_)for(double& v:row)v/=det;
        valid_=true;
    }
    void advance() const noexcept {
        // Local time is indexed by the packet's original send tick. Plant
        // motion starts only after the configured delivery delay in at().
        static constexpr Config cfg=config();
        const bool stressed=bus_>0.;
        const int age=stressed ? 4:0;
        const int seen=std::max(0,tick_-age-int(.5*bus_+.5));
        const auto basis=tide::basis(tick_*dt,rise_);
        std::array<float,12> q{},dq{},ddq{};
        std::array<float,116> x{};
        x[111]=float(2*age); x[112]=1.f; x[115]=x[111]+float(2*(tick_%10));
        for(int i=0;i<3;++i) {
            const int j=axis[i];
            x[j+24]=i==1 ? float(knee_):0.f;
            x[j]=float(x[j+24]+pos_[seen][i]);
            x[j+12]=float(vel_[seen%16][i]);
            q[j]=float(first_[i]*basis[0].p+second_[i]*basis[1].p);
            dq[j]=float(first_[i]*basis[0].v+second_[i]*basis[1].v);
            ddq[j]=float(first_[i]*basis[0].a+second_[i]*basis[1].a);
        }
        const auto tau=drive_.step(x,cfg,float(bus_),q,dq,ddq,true);
        const auto& p=pos_[tick_];
        const auto& v=vel_[tick_%16];
        const double alpha=stressed ? .39346934028736658 : 1.; // 4 ms pole
        Angles rhs{};
        for(int i=0;i<3;++i) {
            const int j=axis[i];
            play_[i]=stressed ? std::clamp(play_[i],q[j]-.002,q[j]+.002):q[j];
            const double request=cfg.kp[j]*(play_[i]-p[i])-cfg.kd[j]*v[i]+tau[j];
            motor_[i]+=alpha*(std::clamp(request,-limit[i],limit[i])-motor_[i]);
            rhs[i]=motor_[i]-(stressed ? .0025*limit[i]*std::tanh(v[i]/.2):0.);
            for(int k=0;k<3;++k) rhs[i]-=gravity_[i][k]*p[k];
        }
        auto& next=vel_[(tick_+1)%16];
        for(int i=0;i<3;++i) {
            double acc=0.;
            for(int k=0;k<3;++k) acc+=inverse_[i][k]*rhs[k];
            next[i]=v[i]+dt*acc;
            pos_[tick_+1][i]=p[i]+dt*next[i];
        }
        ++tick_;
    }
public:
    Response(double knee_rad,double bus_ms,double rise_s,const Angles& first,const Angles& second) noexcept
        :knee_(knee_rad),bus_(bus_ms),rise_(rise_s),first_(first),second_(second) {
        if(!(knee_>=-.3 && knee_<=3.1 && bus_>=0. && bus_<=20. &&
             rise_>=.049999 && rise_<=.088001))return;
        for(int i=0;i<3;++i)if(!(std::abs(first[i])<=.10 && std::abs(second[i])<=.10))return;
        linearize();
    }
    Response(double knee_rad,double bus_ms,double rise_s,const Path& path) noexcept
        :Response(knee_rad,bus_ms,rise_s,{path[0],path[1],path[2]},{path[3],path[4],path[5]}) {}
    bool valid() const noexcept {return valid_;}
    Angles at(double t_s) const noexcept {
        if(!valid_ || !(t_s>bus_*.001 && t_s<=.5))return {};
        const double index=std::clamp((t_s-bus_*.001)/dt,0.,250.);
        const int r=int(std::ceil(index)),l=int(index);
        while(tick_<r) advance();
        Angles result{};
        for(int i=0;i<3;++i)result[i]=std::lerp(pos_[l][i],pos_[r][i],index-l);
        return result;
    }
    Angles operator()(double t_s) const noexcept {return at(t_s);}
};
} // namespace reach
