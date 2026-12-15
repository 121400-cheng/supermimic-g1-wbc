#pragma once

#include "../arc_rt/inverse_model.hpp"
#include "g1_realtime_controller.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace span {

// Incremental swing trajectory only. The receiver supplies the entire nominal
// policy PD and proportional trajectory term. It has zero velocity target.
class Drive {
    using Joint=std::array<float,12>;
    using Input=std::array<float,116>;
    using Config=supermimic::G1RealtimeController::Config;
    static constexpr int axis[3]{0,3,4};
    Joint raw_{}, applied_{}, lost_{};
    static double coefficient(double knee,int k) noexcept {
        const double w=std::clamp((knee-.2)*2.,0.,2.);
        const int i=w>1. ? 1 : 0;
        const auto& m=arc::inverse_model::coefficients;
        return m[i][k]+(w-i)*(m[i+1][k]-m[i][k]);
    }
public:
    void reset() noexcept { raw_={}; applied_={}; lost_={}; }

    Joint step(const Input& x, const Config& cfg, float actuator_ms,
               const Joint& q, const Joint& dq, const Joint& ddq, bool enabled) noexcept {
        const double age=x[111], horizon=age+actuator_ms;
        if (!enabled || !(x[112]==1 && age>=0 && age<=20 && actuator_ms>=0 &&
                actuator_ms<=20 && horizon<=32 && x[115]>=0 && x[115]+actuator_ms<60)) {
            reset(); return {};
        }
        for (int j=0;j<12;++j) {
            if (!(std::abs(q[j])<=.10f && std::abs(dq[j])<=8 && std::abs(ddq[j])<=1000 &&
                  std::isfinite(x[j]) && std::isfinite(x[12+j]) && std::isfinite(x[24+j]) &&
                  cfg.kp[j]>0 && std::isfinite(cfg.kp[j]) && cfg.kd[j]>=0 && std::isfinite(cfg.kd[j]) &&
                  cfg.torque_limit[j]>0 && std::isfinite(cfg.torque_limit[j]))) {
                reset(); return {};
            }
        }
        for (int base : {0,6}) {
            bool active=false;
            for (int a:axis) active |= q[base+a]!=0 || dq[base+a]!=0 || ddq[base+a]!=0;
            const double knee=x[base+3]+.001*horizon*x[base+15];
            for (int i=0;i<3;++i) {
                const int j=base+axis[i];
                if (!active) { raw_[j]=applied_[j]=lost_[j]=0.f; continue; }
                const double k=cfg.kp[j], d=cfg.kd[j], limit=cfg.torque_limit[j];
                // Remove only the incremental velocity damping from local PD.
                const double cap=std::min(4.,.06*limit);
                double inertia=0., gravity=0.;
                for (int a=0;a<3;++a) {
                    const int col=base+axis[a];
                    inertia+=coefficient(knee,3*i+a)*ddq[col];
                    gravity+=coefficient(knee,9+3*i+a)*q[col];
                }
                const double v=x[12+j], e=double(x[24+j])-x[j];
                const double now=k*(e+q[j])-d*v;
                const double receipt=now-k*.001*horizon*v;
                const double load=std::clamp(std::max(std::abs(now),std::abs(receipt))/limit,0.,1.);
                // A clipped ballistic rise loses impulse. Translate the causal
                // impulse imbalance back to a bounded velocity correction.
                const double debt=std::clamp(36.*lost_[j],-.65*cap,.65*cap);
                // As a requested velocity consumes the available effort,
                // reduce the inertial term first to avoid sharp reversals.
                const double speed=d*dq[j];
                const double reserve=1./(1.+std::pow(speed/cap,2.));
                const bool lowering=q[j]*dq[j]<0.;
                // Approximate incremental position lost to transport, with
                // extra lead on the return. No raw policy error feedback.
                const double advance=.001*actuator_ms*(lowering ? 1.25 : 1.);
                double tau=gravity+speed+debt+inertia*reserve+advance*k*dq[j];
                // Stressed-link priors, not measured joint friction or temperature.
                // Keep their feedforward effect differential at the measured speed.
                if (actuator_ms>0) {
                    tau+=.0025*limit*(std::tanh((v+dq[j])/.2)-std::tanh(v/.2));
                    if (tau*(v+dq[j])>0.) tau*=1.+.03*(.4+.6*load);
                }
                // Approximate a 4 ms discrete-pole inverse with load-dependent
                // bandwidth and partial bus phase advance. Never read future samples.
                const double current=std::clamp(tau,-cap,cap);
                const double lead=actuator_ms>0 ?
                    1./std::expm1(2./(4.*(1.+.28*load)))+(lowering ? .6 : .35)*actuator_ms : 0.;
                const double extra=std::clamp(lead*(current-raw_[j]),-.30*cap,.30*cap);
                raw_[j]=static_cast<float>(current);
                // Allocate a small speed-dependent torque reserve. At the end
                // of a quintic return, 3*|q/dq| estimates remaining seconds.
                // Start releasing early enough to slew into the zero request.
                const double release=lowering ? .6*2.4*std::abs(q[j]/dq[j])/.002 : cap;
                const double allowance=std::min(cap*(1.-.09*(1.-reserve)),release);
                const double wanted=std::clamp(current+extra,-allowance,allowance);
                const double rate=std::clamp(wanted,applied_[j]-.6,applied_[j]+.6);
                // Loss of permission or headroom overrides slew immediately.
                const double margin=std::min(cap,std::max(0.,(.90-load)*limit));
                applied_[j]=static_cast<float>(std::clamp(rate,-margin,margin));
                // Leaky impulse balance uses only incremental requests and
                // this proposal, never delivered torque. Forget under load.
                const double deficit=gravity+speed+inertia-applied_[j];
                const double forget=lowering ? 30. : std::clamp(k/std::max(1.,d),10.,35.);
                lost_[j]=margin<cap ? 0.f : static_cast<float>(
                    std::clamp((1.-.002*forget)*lost_[j]+.002*deficit,-.04*cap,.04*cap));
            }
        }
        return applied_;
    }
};
} // namespace span
