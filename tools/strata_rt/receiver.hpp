#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace strata {

// Receive-time filter for the three authorised sagittal increments.
// Tick once per 2 ms, including holds. Never edit the packet in place.
class Receiver {
    using Joint = std::array<float,12>;
    // Fitted only on historical Tempo fixtures. Three phase gains by axis,
    // growth bound (Nm/tick), retained braking slope, braking attenuation,
    // drive attenuation, final release and extra age above 8 ms.
    static constexpr double tuning[]{
        .975,1.,.975, .95,1.,.975, .975,.95,.95,
        .95,.70, .35,.35,.35, 0.,0.,0., .35,0.};
    static constexpr int axis[]{0,3,4};
    static constexpr double cap[]{4.,4.,3.};
    Joint last_{},target_{},sent_{};
    std::array<double,3> velocity_{},braking_{};
    int side_{-1},time_{},age_{},rise_{};
public:
    void reset() noexcept { *this=Receiver{}; }
    // Call after the receiver's final headroom check, including vetoes.
    void commit(const std::array<float,12>& installed) noexcept { last_=installed; }

    Joint step(const Joint& bias, const Joint& raw_ff, int side, int elapsed_ms,
               int rise_ms, int age_ms, bool new_packet, bool enabled) noexcept {
        if(!enabled || (side!=0 && side!=1) || age_ms<0 || age_ms>24 ||
           rise_ms<50 || rise_ms>88 || elapsed_ms<0 || elapsed_ms>=rise_ms+172){
            reset(); return {};
        }
        const int base=6*side;
        bool any=false;
        for(int a=0;a<3;++a){
            const int j=base+axis[a];
            if(!(std::abs(raw_ff[j])<=cap[a]+1.e-5 && std::abs(bias[j])<=.055001f)){
                reset(); return {};
            }
            any |= raw_ff[j]!=0.f;
        }
        if(!any){reset();return {};}
        if(!new_packet && (side!=side_ || rise_ms!=rise_ || elapsed_ms!=time_ ||
                age_ms!=age_+2 || target_!=bias || sent_!=raw_ff)){
            reset(); return {};
        }
        // elapsed + age is the local clock relative to the beginning of
        // this plan. A hold advances only age. A new arrival may skip sends.
        if(new_packet && (side!=side_ || rise_ms!=rise_))reset();
        if(new_packet && side_>=0 && (elapsed_ms<=time_ ||
                elapsed_ms+age_ms!=time_+age_+2)){
            reset();return {};
        }
        // Reconstruct movement from successive distinct packet phases.
        const int gap=elapsed_ms-time_;
        const double playback=std::clamp(age_ms/8.,0.,1.);
        const double phase=std::clamp((elapsed_ms-rise_ms+16.)/32.,0.,1.);
        const double returning=std::clamp((elapsed_ms-rise_ms-32.)/32.,0.,1.);
        const double left=std::max(0.,double(rise_ms+172-elapsed_ms-2));
        Joint result{};
        for(int a=0;a<3;++a){
            const int j=base+axis[a];
            const double raw=std::clamp(double(raw_ff[j]),-cap[a],cap[a]);
            if(new_packet && gap>0){
                const double v=1000.*(bias[j]-target_[j])/gap;
                const double w=std::clamp(.25*gap,0.,1.);
                velocity_[a]+=w*(std::clamp(v,-2.1,2.1)-velocity_[a]);
                braking_[a]=std::clamp((std::abs(sent_[j])-std::abs(raw))*2./gap,0.,.6);
            }
            const double gain=std::lerp(std::lerp(tuning[a],tuning[3+a],phase),tuning[6+a],returning);
            const double scale=std::lerp(1.,gain,playback);
            const double previous=last_[j];
            const double vel=velocity_[a];
            const double speed=std::min(1.,std::abs(vel));
            const double loss=playback*std::abs(raw)*(
                tuning[11+a]*speed*(raw*vel<0.) + returning*tuning[14+a]*speed*(raw*vel>0.) +
                tuning[17]*std::clamp((elapsed_ms-rise_ms-116.)/26.,0.,1.)*(raw*bias[j]>0.)+
                tuning[18]*phase*std::clamp((age_ms-8.)/8.,0.,1.)*(raw*bias[j]<0.));
            // A held packet must not restart a descending torque ramp.
            // Continue the observed decay at a fraction of the prior slope.
            const double held=!new_packet?tuning[10]*braking_[a]:0.;
            const double intended=std::copysign(std::max(0.,scale*std::abs(raw)-loss),raw);
            const double limited=std::clamp(intended,previous-tuning[9],previous+tuning[9]);
            // A withdrawn or reduced permission overrides the rate limit.
            const double available=held>0.?std::max(0.,std::abs(previous)-held):cap[a];
            const double limit=std::min({std::abs(raw),available,.0001*left*left*left});
            const double aligned=std::clamp(std::copysign(1.,raw)*limited,0.,limit);
            result[j]=float(age_ms ? std::copysign(aligned,raw):raw);
        }
        side_=side; time_=elapsed_ms; age_=age_ms; rise_=rise_ms;
        last_=result; target_=bias; sent_=raw_ff;
        return result;
    }
};

} // namespace strata
