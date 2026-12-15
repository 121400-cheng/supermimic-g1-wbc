#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace harbor {
namespace inference {
#include "../confluence_contact_kernel.cpp"
#include "harbor_pack.inc"
}  // namespace inference

struct Audit {
    int hLocal{-1};
    double hLong{}, hShort{}, hBlend{};
    bool hLatch{};
    double hScale{1.}, hCost{};
    bool hReject{}, hApplied{};
};

// A confirmed prospective load transfer only tapers the existing stance
// and waist assistance. It cannot post another plan, alter swing or latch
// additional torque. One monotone release per adopted trajectory.
struct Taper {
    int votes{}, ramp{};
    bool latched{};
    double advance(double p, bool actuate) noexcept {
        votes = p >= inference::cut ? votes + 1 : 0;
        latched |= votes >= 3;
        if (!latched || !actuate) return 1.;
        ramp = std::min(12, ramp+1);
        const double u = ramp / 12.;
        return 1. - .20*u*u*(3.-2.*u);
    }
};

class Window {
    std::array<double, 17> x_{};
    std::array<std::array<double, 13>, 13> z_{};
    double prior_[100]{};
    std::uint64_t start_{};
    int side_{}, k_{-1};
    Taper taper_{};

    template<class A>
    static bool valid(const A& a) noexcept {
        return std::all_of(a.begin(),a.end(),[](double f){return std::isfinite(f);});
    }

    // Only the +10 ms target is actionable. Reuse trained layers, feature
    // normalization, long prior and the near threshold, skip the 100-MLP sweep.
    double rolling() const noexcept {
        using namespace inference;
        float a[features];
        for(int j=0;j<17;++j)
            a[j]=float(std::clamp((x_[j]-scales[17+j])/scales[j],-4.,4.));
        const int t=k_+5;
        const double phase=(2*t-x_[0])/30.;
        a[17]=float(std::clamp(phase,-4.,4.));
        a[18]=float(std::tanh(2.*phase));
        a[19]=float((t-50)/25.);
        a[20]=a[21]=.5f;
        int pos=22;
        for(int tap:{0,5,12}){
            const auto& v=z_[std::max(0,k_-tap)%13];
            for(int j=0;j<13;++j)
                a[pos++]=float(std::clamp((v[j]-scales[34+j])/scales[47+j],-4.,4.));
        }
        return bus(pack,a);
    }

public:
    void reset() noexcept { k_=-1; taper_={}; }

    template<class Effect>
    void step(std::string_view mode, std::uint64_t tick, bool authorized, Effect& e) noexcept {
        using Clock=std::chrono::steady_clock;
        Audit& h=e.h;
        const auto& m=e.plan;
        if(!authorized) {reset();return;}
        if(e.planAdmit) {
            reset(); k_=0; start_=tick; side_=m.side;
        }
        if(k_<0) return;
        const auto begin=Clock::now();
        const auto finish=[&]{
            h.hCost=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
        };
        const auto reject=[&]{ reset(); h.hReject=true; finish(); };
        if(tick!=start_+k_ || (side_!=0 && side_!=1) ||
           (m.stage && (m.side!=side_ || std::abs(m.millis-2*k_)>1.e-4))) return reject();
        if(k_>=96) {
            // Continue the latched fade for the full trajectory tail. No
            // extrapolation beyond the validated 200 ms prediction horizon.
            if (!m.stage) { reset(); return; }
            h.hScale=taper_.advance(0.,mode!="hwatch");
            h.hLatch=taper_.latched;
            ++k_;
            finish();
            return;
        }
        if(k_==0) {
            x_={double(e.chosen),double(e.supportProb),double(e.dz),double(e.lip.deck),
                double(e.peak_speed),double(e.tilt_rad),double(e.drift_mm),double(e.hazard),
                double(e.vx600),double(e.slow),double(e.pair_p),double(e.next_risk),
                double(e.fore),double(e.chosenZ),double(e.extension),double(m.rise_ms),double(e.used_ms)};
            if(!m.stage || !valid(x_) || x_[0]<=0 || x_[0]>200 || x_[1]<0 || x_[1]>1)
                return reject();
            using namespace inference;
            if(!launch(bank,int(std::size(bank)/118),width,scales,x_.data(),prior_))
                return reject();
        }
        auto& z=z_[k_%13];
        int i=0;
        for(int foot:{side_,1-side_}){
            z[i++]=e.score[foot]; z[i++]=e.risk[foot];
            z[i++]=e.steady.scores[foot]; z[i++]=e.adaptive.scores[foot];
            z[i++]=e.early.scores[foot];
        }
        z[10]=e.adaptive.window_ms; z[11]=e.lip.deck; z[12]=e.age;
        if(!valid(z)) return reject();
        h.hLocal=k_;
        h.hLong=prior_[k_+4];
        h.hShort=rolling();
        h.hBlend=.25*h.hLong+.75*h.hShort;
        if(!std::isfinite(h.hBlend)) return reject();
        const double p=mode=="hlong"?h.hLong:mode=="hshort"?h.hShort:h.hBlend;
        h.hScale=taper_.advance(p,mode!="hwatch" && m.stage);
        h.hLatch=taper_.latched;
        ++k_;
        finish();
    }
};
}  // namespace harbor
