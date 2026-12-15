        double fit=0.,peak=0.,robust=0.,duty=0.,ffAt=0.,veto=0.;
        if(dynamic && tr.installOn){
            // Preserve both the original clearance cuts and the switched solution
            // as a feasibility filter, then score the predicted installed motion.
            const double mix=tr.firstPlan ? strata::evaluate({1000.*fore,tr.drift_mm,
                tr.tilt_rad,tr.hazard,tr.slow,tr.next_risk,tr.vx600,tr.pair_p}).authority : 1.;
            for(int scenario:{0,1}){
                accord::Installed installed(q[3],bus,rise,path);
                installed.configure(tr.ends,mix,scenario==1);
                const auto projected=linear.solve(installed,bus,stanceRise,ext,roll,pitch,load,true);
                ++tr.installSolves;
                tr.maxResidual=std::max(tr.maxResidual,projected.residual);
                const double weight=scenario?.30:.70;
                const double error=installed.loss();
                const double jump=installed.peak();
                peak=std::max(peak,jump);
                fit+=weight*error;
                duty=projected.duty;
                if(!scenario)ffAt=installed.kneeAt(center);
                const auto frameAt=[&](double t){
                    const auto gravity=tr.motion->up(t);
                    const Vec u{gravity[0],gravity[1],gravity[2]};
                    auto angles=q;
                    for(int j=0;j<6;j++)angles[j]+=forecast.q(6*side+j,t);
                    const auto deflection=installed.at(t);
                    for(int j=0;j<3;j++)angles[sagittal[j]]+=deflection[j];
                    const double deck=terrain_.deck-forecast.dz(t)-projected.at(projected.foot,t);
                    return Knot(Sole(angles,side),u,forward_at(u),lip-x[42]*t,deck,t);
                };
                double shortfall=0.;
                auto last=frameAt(center-.024);
                for(int i=0;i<12;++i){
                    auto sample=frameAt(center-.020+.004*i);
                    const auto swept=sweep(last,sample,spread);
                    last=sample;
                    const double z=swept.capsule<0?.040:std::min(swept.clearance,.040);
                    if(!variant)witness[scenario][i]=z;
                    veto=std::max(veto,witness[scenario][i]-z);
                    shortfall+=std::pow(std::max(0.,.012-z),2)/12.;
                }
                const double jerk=std::max(0.,jump-.95);
                robust+=weight*(shortfall+.40*error+.000006*jerk*jerk+
                    .32*projected.peak_y*projected.peak_y+
                    .000004*std::pow(std::min(2.,projected.utilization),2));
                if(variant && (veto>.00005 || projected.residual>1.e-7 ||
                   projected.peak_z>.02 || projected.utilization>1.)){
                    ++tr.installVeto;
                    return;
                }
            }
            objective+=robust;
        }
