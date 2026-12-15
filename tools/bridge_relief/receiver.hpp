#pragma once
#include "../bridge_drive/link.hpp"

namespace relief {
// Experimental adapter. Configure before a sequence; never changes a packet.
class Receiver {
    bridge::Receiver peer_{};
    bridge::Joint last_{},previous_{};
    double other_{},knee_{};
    int held_{};
    int side_{-1},rise_{};
    std::array<bool,12> falling_{};
public:
    Receiver(double other,double knee) noexcept
        : other_(std::clamp(other,0.,.60)),knee_(std::clamp(knee,0.,.60)) {}
    void reset() noexcept {peer_.reset();last_={};held_=0;side_=-1;falling_={};previous_={};}
    void observe(const std::array<float,29>& q,const std::array<float,29>& dq,
                 const std::array<float,29>& desired) noexcept {
        peer_.observe(q,dq,desired);
    }
    void commit(const bridge::Joint& actual) noexcept { last_=actual;peer_.commit(actual); }
    bridge::Joint step(const bridge::Joint& bias,const bridge::Joint& sent,
            int side,int t,int rise,int age,bool fresh,bool enabled) noexcept {
        auto out=peer_.step(bias,sent,side,t,rise,age,fresh,enabled);
        if(!enabled || age<0 || age>24 || !pulse::detail::valid(bias,sent,side,t,rise)){
            reset();return {};
        }
        held_=fresh?0:std::min(12,held_+1);
        if(fresh){
            for(int j=0;j<12;++j)falling_[j]=side==side_ && rise==rise_
                && sent[j]*previous_[j]>0.f && std::abs(sent[j])<std::abs(previous_[j]);
            previous_=sent; side_=side; rise_=rise;
        }
        if(held_ && age>0)for(int i=0;i<3;++i){
            const int j=side*6+pulse::detail::axis[i];
            if(!falling_[j])continue;
            const double rate=i==1?knee_:other_;
            const double v=std::abs(double(out[j]));
            const double floor=std::max(0.,std::abs(double(last_[j]))-.60);
            // Prefer the lower authority or veto. This extra soft ramp
            // cannot raise the magnitude or demand faster unloading.
            const double cap=std::max(floor,std::abs(double(sent[j]))-rate*held_);
            out[j]=float(std::copysign(std::min(v,cap),out[j]));
        }
        commit(out);
        return out;
    }
};
} // namespace relief
