#pragma once
// Software-in-the-loop only. No remote rearm. The hold controller needs
// continuous fresh joint and IMU samples and a powered local actuator bus.
#include "../arc_recovery/local.hpp"

namespace span_handoff {
using namespace arc_recovery;

struct Balance {
    static constexpr int window=80, ramp=150;  // 160 and 300 ms at 500 Hz
    struct Sample {
        std::array<float,kNumJoints> q{}, torque{};
        float gx{},gy{},gyro{},speed{},tilt{};
    };
    std::array<Sample,window> history{};
    Sample mean{};
    int n=0, start=-1;
    float gyro{},speed{},tilt{};

    void observe(const G1LowState& s,const G1LowCmd& c) {
        auto& v=history[n++%window];
        v.q=s.q;
        v.torque=c.tau_total;
        v.gx=s.projected_gravity[0];
        v.gy=s.projected_gravity[1];
        v.tilt=-s.projected_gravity[2];
        v.gyro=0;
        v.speed=0;
        for(float rate:s.imu_ang_vel) v.gyro+=rate*rate;
        for(int j=0;j<15;++j) v.speed+=s.dq[j]*s.dq[j]/15;
    }
    bool capture(int tick) {
        if(n<window || start>=0) return false;
        mean={};
        gyro=speed=0;
        tilt=1;
        for(const auto& v:history) {
            gyro+=v.gyro/window;
            speed+=v.speed/window;
            tilt=std::min(tilt,v.tilt);
            mean.gx+=v.gx/window;
            mean.gy+=v.gy/window;
            for(int j=0;j<kNumJoints;++j){
                mean.q[j]+=v.q[j]/window;
                mean.torque[j]+=v.torque[j]/window;
            }
        }
        gyro=std::sqrt(gyro);
        speed=std::sqrt(speed);
        if(tilt<.966f || gyro>.50f || speed>.65f) return false;
        start=tick;
        return true;
    }
    bool holding(int t) const {return start>=0 && t>=start+ramp;}
    void mix(G1LowCmd& c,const G1LowState& s,int t) const {
        const float a=std::clamp(float(t-start)/ramp,0.f,1.f);
        const float w=a*a*(3-2*a);
        const float pitch=std::clamp(100*(s.projected_gravity[0]-mean.gx)
                            +15*s.imu_ang_vel[1],-15.f,15.f);
        const float roll=std::clamp(-70*(s.projected_gravity[1]-mean.gy)
                            +9*s.imu_ang_vel[0],-10.f,10.f);
        constexpr float kp[]={380,360,180,360,260,135,380,360,180,360,260,135,100,135,135};
        constexpr float kd[]={17,17,9,16,9,6,17,17,9,16,9,6,6,8,8};
        for(int j=0;j<kNumJoints;++j) {
            float p=j<15?kp[j]:18;
            float d=j<15?kd[j]:1.2f;
            float bias=mean.torque[j];
            if(j==4 || j==10) bias+=pitch;
            if(j==5 || j==11) bias+=roll;
            // Cross-fade elastic effort, not only the target. D is mixed separately.
            const float joint=(1-w)*c.kp[j]*c.q_des[j]+w*(p*mean.q[j]+bias);
            c.kp[j]=(1-w)*c.kp[j]+w*p;
            c.kd[j]=(1-w)*c.kd[j]+w*d;
            c.q_des[j]=joint/c.kp[j];
        }
    }
};

class Controller {
    static const char* setting(const char* key){
        const char* value=std::getenv(key);
        if(!value || !*value) throw std::invalid_argument(key);
        return value;
    }
    const std::string mode_{setting("SPAN_MODE")}, fault_{setting("SPAN_FAULT")};
    int block_=std::stoi(setting("SPAN_BLACKOUT"))/2;
    std::ofstream log_{setting("SPAN_AUDIT")};
    Drive remote_{8'000'000};
    OnnxPolicyRunner net_{setting("SPAN_NET")};
    G1RealtimeController local_;
    Packet output_{};
    Balance balance_{};
    int previous_=-1,trip_=-1;
    bool armed_{};
    const char* latch_{};
    void stop(const char* why) { if(!latch_) latch_=why; }
    static Time remote_clock(Time us) {
        return epoch + us*1000 + 8'250'000 + us/10;
    }
public:
    explicit Controller(const Config& cfg):local_(net_,cfg){
        if(net_.is_perceptive() || (mode_!="net" && mode_!="cut" && mode_!="hold"))
            throw std::invalid_argument("Invalid controller or model");
        if(fault_!="normal" && fault_!="nan" && fault_!="imu" && fault_!="stale" &&
           fault_!="estop" && fault_!="revoke" && fault_!="deny" && fault_!="bus_stop" &&
           fault_!="blend_stop" && fault_!="blend_stale")
            throw std::invalid_argument("Invalid fault");
        log_.exceptions(std::ios::badbit|std::ios::failbit);
        log_<<"tick,armed,expired,phase,reason,projected,age_us,max_ratio,network_calls,gate_start,gyro,speed,tilt,abs_nm\n";
    }
    const Packet& apply(int k,Packet rx,const Config& cfg,G1LowState s){
        const uint64_t now=k*2000ULL;
        const bool blocked=k>=block_ && k<block_+27;
        if(trip_>=0 && k==trip_+1550) {
            if(fault_=="blend_stop") stop("external_estop");
            if(fault_=="blend_stale") s.timestamp_us-=2000;
        }
        if(trip_>=0 && k==trip_+2250){
            if(fault_=="nan") s.q[0]=NAN;
            if(fault_=="imu") s.projected_gravity.fill(0);
            if(fault_=="bus_stop") rx.cmd.estop_active=true;
            if(fault_=="stale") s.timestamp_us-=2000;
            if(fault_=="estop") stop("external_estop");
            if(fault_=="revoke") stop("revoked");
        }
        if(rx.cmd.estop_active) stop("upstream_estop");
        if(k!=previous_+1) stop("local_clock");
        previous_=k;
        if(!valid(s,now)) stop("sensor");
        if(trip_<0) {
            if(!rx.cmd.policy_seq && !blocked) output_=rx;
            else{
                const Stamp incoming{rx.seq,rx.cmd.policy_seq,remote_clock(rx.source_us),remote_clock(rx.sent_us)};
                const auto decision=remote_.poll(epoch+k*2*ms,blocked?nullptr:&incoming);
                if(decision==Verdict::accept) output_=rx;
                else if(decision==Verdict::damp){
                    trip_=k;
                    if(std::string(remote_.reason())!="expired_hold" || !armed_) stop("remote_stop");
                } else if(decision==Verdict::hold && blocked && now-output_.sent_us>=20000 &&
                    fault_!="deny" && !latch_) armed_=true;
            }
        }
        const int t=k-trip_;
        int projected=0;
        float peak=0,effort=0;
        const char* phase="remote";
        if(trip_>=0 && !latch_){
            if(s.projected_gravity[2]>-.70f) stop("tilt");
            if(t>=5000 || (mode_=="cut" && t>=1500)) stop("deadline");
        }
        if(trip_>=0 && !latch_){
            if(t==0) local_.reset(s);
            G1LowCmd c{};
            uint64_t source=now;
            if(!balance_.holding(t)){
                c=local_.step_sim_500hz(s,Command4D{0,0,0,.73f},nullptr,now);
                source=local_.action_source_us();
                phase="net";
                if(c.estop_active || source>now || now-source>=20000) stop("local_watchdog");
            }
            if(mode_=="hold" && !latch_){
                if(balance_.start<0 && t>=1500 && t%10==0) balance_.capture(t);
                if(balance_.start>=0){
                    phase=balance_.holding(t)?"hold":"blend";
                    balance_.mix(c,s,t);
                }
            }
            if(!latch_ && (projected=project(c,s,cfg))<0) stop("bad_command");
            if(!latch_){
                if(balance_.start<0) balance_.observe(s,c);
                for(int i=0;i<kNumJoints;++i){
                    peak=std::max(peak,std::abs(c.tau_total[i])/cfg.torque_limit[i]);
                    effort+=std::abs(c.tau_total[i]);
                }
                output_={c,source,now,0};
            }
        }
        if(latch_){
            phase="damp";
            output_={damping(cfg.kd_estop),now,now,0};
        }
        if(k>=block_) log_<<k<<','<<armed_<<','<<(trip_>=0)<<','<<phase<<','
            <<(latch_?latch_:"none")<<','<<projected<<','<<now-output_.source_us<<','<<peak
            <<','<<local_.policy_ticks()<<','<<balance_.start<<','<<balance_.gyro<<','
            <<balance_.speed<<','<<balance_.tilt<<','<<effort<<'\n';
        return output_;
    }
    bool done(int k) const {return trip_>=0 && k+1>=trip_+5500;}
};
}  // namespace span_handoff
