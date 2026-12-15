// Isolated single-axis bench. Keep receiver packet IDs out of the compensators.
#include "cadence_rt/dynamic.hpp"
#include "foresight_rt/lead.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

namespace {
constexpr double dt=.002, kp=99.09842777666111, kd=6.308801853496639, limit=20., inertia=.085;
constexpr int joint=3;
using Config=supermimic::G1RealtimeController::Config;

struct Axis {
    cadence::Dynamic motor;
    double q{},v{},tau{},ref_sse{},target_sse{},peak{};
    int sat{},nonzero{},clamped{};
    std::vector<double> angle,speed,commands;
    foresight::Lead lead;
    float last{};
    explicit Axis(double initial) : q(initial) { motor.configure("dynamic"); }

    // Called before sampling the forward bus for this control tick.
    float compensate(int mode, const Config& cfg, float target, float past_target,
                     float estimate, int tick) {
        const float position=static_cast<float>(tick<4 ? angle.front() : angle[tick-4]);
        const float velocity=static_cast<float>(tick<4 ? 0. : speed[tick-4]);
        if (mode==1) {
            foresight::LeadInput x{};
            x[joint]=position; x[joint+12]=velocity; x[joint+24]=target;
            x[111]=8.f; x[112]=1.f; x[115]=8.f+2.f*(tick%10);
            return lead.step(x,cfg,8.f,-1,false).lead[joint];
        }
        if (mode<2 || tick<10) return 0.f;
        // Alternative: first-order target extrapolation without velocity alignment.
        // Limit slew and reduce the offset near local PD saturation, as in Lead.
        const float budget=mode==2 ? 8.f : estimate;
        const float delta=(target-past_target)*budget/20.f;
        const float wanted=std::clamp(delta,-.006f,.006f);
        last=std::clamp(wanted,last-.0015f,last+.0015f);
        const float now=cfg.kp[joint]*(target-position)-cfg.kd[joint]*velocity;
        const float next=now-cfg.kp[joint]*.001f*(8.f+budget)*velocity;
        const float ratio=std::max(std::abs(now),std::abs(next))/cfg.torque_limit[joint];
        return last*std::clamp((.85f-ratio)*4.f,0.f,1.f);
    }
    void integrate(int installed) {
        const double received=installed<0 ? commands.front() : commands[installed];
        const double pd=kp*(received-q)-kd*v;
        sat+=std::abs(pd)>limit;
        tau=motor.apply(joint,std::clamp(pd,-limit,limit),v,limit,tau,1.-std::exp(-dt/.004));
        v+=dt*tau/inertia;
        q+=dt*v;
    }
    void emit() const {
        std::cout << ref_sse << ' ' << target_sse << ' ' << sat << ' ' << motor.stats().dynamic_clipped
                  << ' ' << nonzero << ' ' << clamped << ' ' << peak << '\n';
    }
};

int run(int n) {
    if (n<20 || n>10000) return 1;
    Config cfg{};
    cfg.kp.fill(kp); cfg.kd.fill(kd); cfg.torque_limit.fill(limit);
    std::vector<Axis> axes;
    std::vector<int> installed;
    axes.reserve(5);
    float estimate=8.f, previous=0.f;
    for (int k=0;k<n;++k) {
        float target,reported;
        int packet;
        if (!(std::cin>>target>>packet>>reported) || !std::isfinite(target) ||
            !(reported>=0.f && reported<=20.f) || packet>k || packet<(k?installed.back():-1)) return 2;
        if (!k) for (int m=0;m<5;++m) axes.emplace_back(target);
        // Recompute the estimator from *prior* receiver IDs, including 3 ticks of ACK delay.
        const int j=k-3;
        if (j>=0 && installed[j]>=0 && (!j || installed[j]!=installed[j-1]))
            estimate=.75f*estimate+.25f*(2.f*(j-installed[j]));
        if (std::abs(reported-estimate)>1.e-4f) return 3;
        previous=k<10 ? target : static_cast<float>(axes[0].commands[k-10]);
        for (int m=0;m<5;++m) {
            auto& a=axes[m];
            a.angle.push_back(a.q);
            a.speed.push_back(a.v);
            const float correction=a.compensate(m-1,cfg,target,previous,estimate,k);
            if (!std::isfinite(correction) || std::abs(correction)>.006001f) return 4;
            a.commands.push_back(static_cast<double>(target)+correction);
            a.peak=std::max(a.peak,static_cast<double>(std::abs(correction)));
            a.clamped+=std::abs(correction)>=.005999f;
            a.nonzero+=correction!=0;
        }
        installed.push_back(packet);
        for (int m=0;m<5;++m) {
            auto& a=axes[m];
            a.integrate(m==0?k:packet);
            if (!std::isfinite(a.q) || std::abs(a.q)>10. || a.motor.stats().invalid_inputs) return 5;
            const double err=a.q-axes[0].q;
            a.ref_sse+=err*err;
            a.target_sse+=(a.q-target)*(a.q-target);
        }
    }
    for (auto& a:axes) a.emit();
    return 0;
}
} // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cout.precision(17);
    int n;
    while (std::cin>>n) if (const int result=run(n)) return result;
    return std::cin.eof()?0:6;
}
