#pragma once
#include "pulse_hold/trim.hpp"

// Test fixture only. Both owners share the original clock, watchdog, request
// caps and stop latch. Nothing in this object can reset or extend authority.
namespace bridge {
using namespace supermimic;

struct Stand {
    static constexpr int first=10750, window=100, steps=500;
    const std::string kind{std::getenv("ACCORD_ARM")};
    std::array<float,kNumJoints> q{}, effort{};
    float gx{},gy{}, pitch{},roll{},dp{},dr{},mix{},gap{};
    int samples{},progress{},retreats{},owner_ticks{},pulse_ticks{},calm{},rise{};
    float extension{};
    bool aborting{},ready{};

    // Local standing impedance. Fixed independently of Pulse's disturbance boost.
    static constexpr float kp(int j) {
        constexpr float gains[]={380,360,180,360,260,135,380,360,180,360,260,135,100,135,135};
        return j<15 ? gains[j] : 18.f;
    }
    static constexpr float kd(int j) {
        constexpr float gains[]={17,17,9,16,9,6,17,17,9,16,9,6,6,8,8};
        return j<15 ? gains[j] : 1.2f;
    }

    void reset_capture() {
        q.fill(0); effort.fill(0);
        gx=gy=pitch=roll=dp=dr=0;
        samples=0;
    }
    void collect(const G1LowCmd& c,const G1LowState& s) {
        ++samples;
        gx+=s.projected_gravity[0]/window;
        gy+=s.projected_gravity[1]/window;
        for(int j=0;j<kNumJoints;++j){
            q[j]+=s.q[j]/window;
            const float tau=c.kp[j]*(c.q_des[j]-s.q[j])-c.kd[j]*s.dq[j];
            effort[j]+=tau/window;
        }
    }

    void balance(const G1LowState& s) {
        if(kind!="bridge" && kind!="straight")return;
        // Estimate leg-supported torso rotation from local encoders and IMU.
        float p=s.projected_gravity[0]-gx, r=gy-s.projected_gravity[1];
        float v=s.imu_ang_vel[1], u=s.imu_ang_vel[0];
        for(int j:{0,6}){
            p+=.4f*(s.q[j]-q[j])+.2f*(s.q[j+3]-q[j+3]);
            r+=.4f*(s.q[j+1]-q[j+1]);
            v+=.4f*s.dq[j]+.2f*s.dq[j+3];
            u+=.4f*s.dq[j+1];
        }
        dp+=.2f*(v-dp); dr+=.2f*(u-dr);
        auto dz=[](float x,float z){return x-std::clamp(x,-z,z);};
        auto slew=[](float a,float target,float bound){
            return std::clamp(a+std::clamp(target-a,-.8f,.8f),-bound,bound);
        };
        pitch=slew(pitch,230*dz(p,.002f)+43*dz(dp,.025f),12);
        roll=slew(roll,200*dz(r,.002f)+37*dz(dr,.025f),8);
    }

    template<class Config,class Support>
    bool update(G1LowCmd& c,pulse::Trim& origin,const G1LowState& s,
                const Config& cfg,int t,const Support& f){
        gap=0;
        if(progress<steps) {
            ++pulse_ticks;
            if(!origin.rest(c,s,cfg,t,f))return false;
            if(kind=="pulse" || kind=="brake" || t<first-window)return true;
            if(kind!="pose" && kind!="load" && kind!="bridge" && kind!="straight")return false;
            ready=f.weight>.25f && f.weight<.75f && f.confidence>.98f &&
                s.projected_gravity[2]<-.98f && std::hypot(f.vx,f.vy)<.04f &&
                origin.boost<1e-5f && origin.detector<.65f;
            if(!progress){
                if(!ready){reset_capture();return true;}
                if(samples<window){collect(c,s);return true;}
            }
            if(!ready && !aborting){aborting=true;++retreats;}
            // Returning to Pulse is slew limited. Restart with fresh measurements.
            if(aborting) {
                progress=std::max(0,progress-10);
                if(!progress){aborting=false;mix=0;reset_capture();return true;}
            } else ++progress;
            const float u=float(progress)/steps;
            mix=std::clamp(u*u*u*(10.f+u*(-15.f+6.f*u)),0.f,1.f);
            if(progress==steps)mix=1;
        } else {
            ++owner_ticks;
            c={};
        }
        balance(s);
        // Optional stand-only extension. Motion freezes during a disturbance,
        // but the ankle feedback and the unconditional stop remain operative.
        if(kind=="straight" && owner_ticks>0){
            const bool still=f.confidence>.98f && f.weight>.25f && f.weight<.75f &&
                s.projected_gravity[2]<-.98f && std::hypot(f.vx,f.vy)<.04f &&
                std::hypot(dp,dr)<.16f;
            calm=still?std::min(100,calm+1):0;
            if(calm==100)rise=std::min(rise+1,900);
            const float u=float(rise)/900;
            extension=std::clamp(std::min(q[3],q[9])-.12f,0.f,.14f)*
                u*u*u*(10.f+u*(-15.f+6.f*u));
        }
        for(int j=0;j<kNumJoints;++j){
            const bool ankle=(j==4 || j==5 || j==10 || j==11);
            const float correction=(j==4 || j==10)?pitch:(j==5 || j==11)?roll:0.f;
            const float k=kp(j), d=kd(j);
            const float cap=std::min(19.f,(ankle?.26f:.285f)*cfg.torque_limit[j]);
            const float bias=kind=="pose"?0:effort[j];
            float ref=q[j];
            if(j==0 || j==6)ref+=.47f*extension;
            if(j==3 || j==9)ref-=extension;
            if(j==4 || j==10)ref+=.53f*extension;
            const float next=std::clamp(k*(ref-s.q[j])-d*s.dq[j]+bias+correction,-cap,cap);
            const float old=c.kp[j]*(c.q_des[j]-s.q[j])-c.kd[j]*s.dq[j];
            if(!owner_ticks)gap=std::max(gap,std::abs(next-old));
            const float tau=std::clamp((1-mix)*old+mix*next,-cap,cap);
            c.kp[j]=(1-mix)*c.kp[j]+mix*k;
            c.kd[j]=(1-mix)*c.kd[j]+mix*d;
            c.q_des[j]=s.q[j]+(tau+c.kd[j]*s.dq[j])/c.kp[j];
        }
        return true;
    }
};
} // namespace bridge
