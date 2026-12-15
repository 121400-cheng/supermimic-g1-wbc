// The same linearized 35-DoF body, scan, support schedule and future
// orientation are shared by the two hypotheses. Only commanded paths differ.
if(dynamic && tr.evaluatePair && confluence::active(tr.echo)){
    auto& out=tr.projection;
    out.edge=lip;out.support=load;out.tilt=tr.tilt_rad;
    out.height=1000.*h;out.rise=1000.*best.rise;
    const double mix=tr.firstPlan ? strata::evaluate({1000.*best.fore,tr.drift_mm,
        tr.tilt_rad,tr.hazard,tr.slow,tr.next_risk,tr.vx600,tr.pair_p}).authority : 1.;
    const double delay[]{double(tr.echo.lo),double(tr.fixedBus),double(tr.echo.hi)};
    out.valid=true;
    for(int j=0;j<3;j++){
        const double d=delay[j];
        accord::Installed installed(q[3],d,best.rise,best.path);
        installed.configure(tr.ends,mix,j==2);
        struct Delayed {
            const accord::Installed& trajectory;
            auto at(double t) const noexcept { return trajectory.at(t-.006); }
        } shifted{installed};
        const auto response=linear.solve(shifted,d+6.,.001*tr.stance_rise,tr.extension,
                                         tr.rot_r,tr.rot_p,load,true);
        const auto frameAt=[&](double t){
            const auto gravity=tr.motion->up(t);
            const Vec u{gravity[0],gravity[1],gravity[2]};
            auto angles=q;
            for(int k=0;k<6;k++)angles[k]+=forecast.q(6*side+k,t);
            const auto movement=shifted.at(t);
            for(int k=0;k<3;k++)angles[sagittal[k]]+=movement[k];
            const double deck=terrain_.deck-forecast.dz(t)-response.at(response.foot,t);
            return Knot(Sole(angles,side),u,forward_at(u),lip-x[42]*t,deck,t);
        };
        auto a=frameAt(center-.024);
        double rms=0.,clear=40.;
        for(int i=0;i<12;i++){
            const auto next=frameAt(center-.020+.004*i);
            const auto w=sweep(a,next,spread);
            a=next;
            const double z=w.capsule<0?40.:std::min(1000.*w.clearance,40.);
            clear=std::min(clear,z);
            rms+=std::pow(std::max(0.,12.-z),2)/12.;
        }
        out.trial[j]={clear,std::sqrt(rms),1000.*response.peak_y,response.utilization,
                      response.effort,installed.peak(),1000.*std::sqrt(installed.loss())};
        out.duty=response.duty;
        out.valid&=installed.valid() && response.residual<=1e-7 &&
            response.peak_z<=.02 && std::isfinite(confluence::cost(out.trial[j])) &&
            std::isfinite(clear) && std::isfinite(response.duty);
    }
}
