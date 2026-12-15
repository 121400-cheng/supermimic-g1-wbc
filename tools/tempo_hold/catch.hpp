#pragma once
#include "landing_hold/seat.hpp"

namespace tempo {
using namespace supermimic;
// Powered SIL. Use the same Landing qualification and static reference.
// Neither the scheduled wrench nor a contact label enters this update.
struct Catch : landing::Seat {
    float boost{},detector{},bias_roll{},shared{};
    int latch{};
    template<class Config, class Support>
    bool adapt(G1LowCmd& c,const G1LowState& s,const Config& cfg,int t,const Support& odom) {
        if(mode=="guard") return apply(c,s,cfg,t);
        if(!(mode=="tempo" || mode=="local" || mode=="silent" || mode=="tight") || !(scale==2.f)) return false;
        if(t<start) return true;
        if(captured!=samples || !qualified)return false;
        const float u=std::clamp(float(t-start)/ramp,0.f,1.f);
        gain=u*u*(3-2*u);
        const float g0=s.projected_gravity[0]-gx, g1=gy-s.projected_gravity[1];
        float p=g0,r=g1,dp=s.imu_ang_vel[1],dr=s.imu_ang_vel[0];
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
        detector=std::max({std::hypot(odom.vx,odom.vy)/.055f,std::hypot(p,r)/.035f,
                            std::hypot(fp,fr)/.22f});
        if(detector>=1.f) latch=120;
        else if(latch>0 && detector<.65f)--latch;
        boost+=std::clamp((latch?1.f:0.f)-boost,-.004f,.05f);
        const float b=boost;
        const float factor=.55f+.45f*b;
        pitch=move(pitch,210*zone(p,.002f)+40*zone(fp,.025f),12.f);
        roll=move(roll,175*zone(r,.002f)+35*zone(fr,.025f),8.f);
        // Counter the observed lateral drift using hip roll and opposing knee effort.
        const float response=28*zone(odom.vy,.02f)-45*g1;
        bias_roll=move(bias_roll,mode=="silent"?0.f:b*scale*response,8.f);
        peak=ratio=shared=0;
        clips=0;
        std::array<float,kNumJoints> raw{},cap{},tau{};
        for(int j=0;j<kNumJoints;++j){
            const float k=kp[j]*factor;
            const float d=kd[j]*std::sqrt(factor);
            float a=(j==4||j==10)?pitch:(j==5||j==11)?roll:0;
            if(j==1 || j==7)a+=.7f*bias_roll;
            if(j==3 || j==9)a+=(j==3?-1.f:1.f)*bias_roll;
            const float torque=(1-gain)*c.kp[j]*c.q_des[j]+gain*(k*q[j]+bias[j]+a);
            c.kp[j]=(1-gain)*c.kp[j]+gain*k;
            c.kd[j]=(1-gain)*c.kd[j]+gain*d;
            raw[j]=torque-c.kp[j]*s.q[j]-c.kd[j]*s.dq[j];
            cap[j]=std::min((mode=="tight"?.270f:.285f)*cfg.torque_limit[j],19.f);
            tau[j]=std::clamp(raw[j],-cap[j],cap[j]);
            clips+=tau[j]!=raw[j];
        }
        // Only pass the clipped remainder, once, to the opposite ankle.
        const auto local=tau;
        if(mode!="local")for(int j:{4,5,10,11}){
            const int k=j<6?j+6:j-6;
            const float extra=std::clamp(raw[j]-local[j],-7.f,7.f);
            const float change=std::clamp(tau[k]+extra,-cap[k],cap[k])-tau[k];
            tau[k]+=change;
            shared=std::max(std::abs(change),shared);
        }
        for(int j=0;j<kNumJoints;++j){
            peak=std::max(peak,std::abs(tau[j]));
            ratio=std::max(ratio,std::abs(tau[j])/cfg.torque_limit[j]);
            c.q_des[j]=s.q[j]+(tau[j]+c.kd[j]*s.dq[j])/c.kp[j];
        }
        return true;
    }
};
}
