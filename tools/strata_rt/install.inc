    // Packet extension in this SIL only. The simulated channel preserves the
    // sender sequence, including gaps and repeated packets. Metadata shares
    // that exact identity; no access to a later in-flight trajectory.
    struct RouteStamp {
        uint64_t seq{};
        int side{-1},elapsed{},rise{};
        bool enabled{};
        std::array<float,12> bias{};
    };
    std::array<RouteStamp,64> slots_{};
    uint64_t installed_{};
    strata::Receiver receiver_;
    void mark(const reach::Effect& e,const Cmd& out){
        auto& p=slots_[(tick_+1)%slots_.size()];
        const auto& m=e.plan;
        p={tick_+1,m.side,int(std::lround(m.millis)),int(std::lround(m.rise_ms)),
           e.use_rx && bool(m.stage) && !out.estop_active && out.policy_seq!=0,e.increment};
        for(int j:{0,3,4}) log_ << ',' << (m.stage?out.tau_ff[6*m.side+j]:0.f);
    }
public:
    Cmd install(const Cmd& original,uint64_t seq,uint64_t sent,uint64_t now,const State& s){
        auto result=original;
        const bool fresh=seq!=installed_;
        installed_=seq;
        const auto& p=slots_[seq%slots_.size()];
        const bool valid=seq && p.seq==seq && now>=sent && sent==2000*(seq-1)
                         && now-sent<=24000 && original.policy_seq && !original.estop_active;
        const bool active=valid && p.enabled;
        const int age=valid ? int((now-sent)/1000) : -1;
        std::array<float,12> ff{};
        std::copy_n(original.tau_ff.begin(),12,ff.begin());
        const auto next=receiver_.step(p.bias,ff,p.side,p.elapsed,p.rise,age,fresh,active);
        int clipped=0;
        if(active){
            for(int j:{0,3,4}){
                const int i=6*p.side+j;
                if(!(std::abs(next[i])<=std::abs(ff[i])+1.e-6f && next[i]*ff[i]>=0.f))
                    throw std::logic_error("Increased motor authority");
                const float change=next[i]-ff[i];
                if(change==0.f)continue;
                // Shrinking feedforward can remove a braking torque. Retain
                // the authorised value if the correction increases overload.
                const float base=original.kp[i]*(original.q_des[i]-s.q[i])-original.kd[i]*s.dq[i];
                const float cap=cfg_.torque_limit[i];
                if(!std::isfinite(base) || std::abs(base+next[i])>std::max(.94f*cap,std::abs(base+ff[i]))){
                    ++clipped;continue;
                }
                result.tau_ff[i]=next[i];
                result.tau_total[i]=std::clamp(base+next[i],-cap,cap);
            }
        }
        if(clipped){
            std::array<float,12> actual{};
            std::copy_n(result.tau_ff.begin(),12,actual.begin());
            receiver_.commit(actual);
        }
        log_ << ',' << seq << ',' << active << ',' << fresh << ',' << age << ',' << clipped;
        for(int j:{0,3,4}){
            const int i=valid && p.side>=0 && p.side<=1 ? 6*p.side+j : j;
            log_<<','<<ff[i]<<','<<result.tau_ff[i];
        }
        log_ << '\n';
        return result;
    }
