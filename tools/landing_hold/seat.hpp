#pragma once
// SIL-only, local motor power required. No access to world pose or impulses.
#include "g1_realtime_controller.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <string>

namespace landing {
using namespace supermimic;
struct Seat {
    static constexpr int start=5000, samples=100, ramp=500;
    std::array<float,kNumJoints> q{},bias{},kp{},kd{};
    int captured=0;
    float gx{},gy{},gain{},pitch{},roll{},fp{},fr{},peak{},ratio{};
    int clips=0;
    bool qualified=true;
    const std::string mode=std::getenv("LANDING_ARM");
    const float scale=std::stof(std::getenv("LANDING_SCALE"));
    bool old(int t) const {return t<start+ramp || mode=="anchor";}
    template<class Support>
    void collect(const G1LowState& s,const G1LowCmd& c,const Support& estimator,int t) {
        if(t<start-samples || t>=start) return;
        ++captured;
        float gyro=0;
        for(float x:s.imu_ang_vel) gyro+=x*x;
        qualified=qualified && gyro<.16f && -s.projected_gravity[2]>.98f &&
            estimator.weight>.10f && estimator.weight<.90f && estimator.confidence>.98f &&
            std::hypot(estimator.vx,estimator.vy)<.12f;
        gx+=s.projected_gravity[0]/samples;
        gy+=s.projected_gravity[1]/samples;
        for(int j=0;j<kNumJoints;j++){
            q[j]+=s.q[j]/samples;
            bias[j]+=c.tau_total[j]/samples;
            kp[j]=c.kp[j]; kd[j]=c.kd[j];
        }
    }
    template<class Config>
    bool apply(G1LowCmd& c,const G1LowState& s,const Config& cfg,int t){
        if(t<start || mode=="anchor") return true;
        if(captured!=samples || !qualified || !(scale>=.2f && scale<1.f))return false;
        const float u=std::clamp(float(t-start)/ramp,0.f,1.f);
        gain=u*u*(3-2*u);
        if(mode=="guard") {
            float p=s.projected_gravity[0]-gx, r=gy-s.projected_gravity[1];
            float dp=s.imu_ang_vel[1],dr=s.imu_ang_vel[0];
            for(int i:{0,6}){
                p+=.4f*(s.q[i]-q[i])+.2f*(s.q[i+3]-q[i+3]);
                r+=.4f*(s.q[i+1]-q[i+1]);
                dp+=.4f*s.dq[i]+.2f*s.dq[i+3];
                dr+=.4f*s.dq[i+1];
            }
            fp+=.2f*(dp-fp); fr+=.2f*(dr-fr);
            auto zone=[](float a,float z){return a-std::clamp(a,-z,z);};
            auto move=[](float v,float goal,float cap){
                return std::clamp(v+std::clamp(goal-v,-.8f,.8f),-cap,cap);
            };
            pitch=move(pitch,210*zone(p,.002f)+40*zone(fp,.025f),12.f);
            roll=move(roll,175*zone(r,.002f)+35*zone(fr,.025f),8.f);
        }
        peak=ratio=0;
        clips=0;
        for(int j=0;j<kNumJoints;++j){
            const float p=kp[j]*scale;
            const float d=kd[j]*std::sqrt(scale);
            const float a=(j==4||j==10)?pitch:(j==5||j==11)?roll:0;
            const float torque=(1-gain)*c.kp[j]*c.q_des[j]+gain*(p*q[j]+bias[j]+a);
            c.kp[j]=(1-gain)*c.kp[j]+gain*p;
            c.kd[j]=(1-gain)*c.kd[j]+gain*d;
            const float raw=torque-c.kp[j]*s.q[j]-c.kd[j]*s.dq[j];
            const float cap=std::min(.30f*cfg.torque_limit[j],20.f);
            const float tau=std::clamp(raw,-cap,cap);
            clips+=tau!=raw;
            peak=std::max(peak,std::abs(tau));
            ratio=std::max(ratio,std::abs(tau)/cfg.torque_limit[j]);
            c.q_des[j]=(torque+tau-raw)/c.kp[j];
        }
        return true;
    }
};
}
