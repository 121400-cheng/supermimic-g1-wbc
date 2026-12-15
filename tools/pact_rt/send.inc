        std::copy_n(out.tau_ff.begin(),12,e.authorizedFF.begin());
        const bool shaped=tx_ && e.actuator>0 && e.compensated && m.stage && allowed
                      && !out.estop_active && out.policy_seq;
        const auto next=sender_.step(e.increment,e.authorizedFF,m.side,int(std::lround(m.millis)),
                        int(std::lround(m.rise_ms)),shaped);
        if(shaped){
            e.txActive=1;
            for(int j:{0,3,4}){
                const int k=6*m.side+j;
                if(!(std::abs(next[k])<=std::abs(e.authorizedFF[k])+1.e-6f && next[k]*e.authorizedFF[k]>=0))
                    throw std::logic_error("Increased sender authority");
                if(next[k]==e.authorizedFF[k])continue;
                const float cap=cfg.torque_limit[k];
                const float pd=out.kp[k]*(out.q_des[k]-s.q[k])-out.kd[k]*s.dq[k];
                const float future=pd-.001f*(x[111]+std::max(e.used_ms,e.actuator))*out.kp[k]*s.dq[k];
                const auto valid=[&](float f){
                    return std::isfinite(f) && std::abs(f+next[k])<=std::max(.94f*cap,std::abs(f+e.authorizedFF[k]));
                };
                if(!valid(pd) || !valid(future)){++e.txVeto;continue;}
                out.tau_ff[k]=next[k];
                out.tau_total[k]=std::clamp(pd+next[k],-cap,cap);
            }
            e.ff=0.f;
            std::array<float,12> installed{};
            for(int j=0;j<12;j++){
                installed[j]=out.tau_ff[j];
                e.ff=std::max(e.ff,std::abs(installed[j]));
            }
            sender_.commit(installed);
        }
