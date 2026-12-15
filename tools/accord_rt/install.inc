        // Roll forward the incremental, frozen-background command in send order.
        // No transport metadata or future sensor measurements enter this branch.
        const auto base=drive_.step(x,cfg,float(bus_),q,dq,ddq,true);
        const int phase=2*tick_;
        const int rise=int(std::lround(rise_*1000.));
        const Path path{first_[0],first_[1],first_[2],second_[0],second_[1],second_[2]};
        const auto inv=inverseDrive_.step(x,cfg,float(bus_),q,dq,ddq,true,path,1000.*rise_,phase);
        auto authorized=base;
        for(int j:axis)authorized[j]=float(std::lerp(double(base[j]),double(inv[j]),mix_));
        const bool active=phase<rise+172;
        const auto sent=dual_?tx_.step(q,authorized,0,phase,rise,active):authorized;
        // The stress branch inserts one held packet per 16 ms, then skips ahead.
        // The sender still ticks. The receiver sees the installed phase and age.
        const bool hold=stress_ && tick_%8==5;
        if(!hold){position_=q;sent_=sent;}
        const int elapsed=phase-(hold?2:0);
        const int ageMs=2*int(.5*bus_+.5)+(hold?2:0);
        const auto tau=dual_ ? rx_.step(position_,sent_,0,elapsed,rise,ageMs,!hold,elapsed<rise+172)
                             : legacy_.step(position_,sent_,0,elapsed,rise,ageMs,!hold,elapsed<rise+172);
        q=position_;
        for(int i=0;i<3;i++){
            const int j=axis[i];
            const double w=i==1?2.:1.;
            const double miss=q[j]-pos_[tick_][i];
            loss_+=w*miss*miss;
            peak_=std::max(peak_,std::abs(double(tau[j])-previous_[i]));
            previous_[i]=tau[j];
            if(i==1)kneeFF_[tick_]=tau[j];
        }
