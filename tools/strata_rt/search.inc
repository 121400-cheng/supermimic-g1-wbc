// Search around the protected Landing solution. Every accepted candidate is
// replayed through a local incremental motor response before changing the plan.
if(tr.search && tr.motion && mode.place) {
    const auto initial=best;
    const auto forward=mid.jacobian(midfoot,fw);
    const double load=std::clamp(tr.motion->support(1-side,center),0.,1.);
    const double below=arc::geometry(other,1-side,initial_up).sole-terrain_.deck;
    const bool eligible=h>=.002 && std::abs(below)<=.050 && other[3]>=.19 && other[3]<=1.55;
    const double g=eligible ? std::clamp((h+.004)/.030,.2,1.)*std::clamp(goal_/.012,.25,1.):0.;
    const double neutral=std::min(.030,.04*other[3])*g;
    const double roll0=g*std::clamp(.19*x[40]-.015*x[36],-.016,.016);
    const double pitch0=g*std::clamp(-.19*x[39]-.015*x[37]-.20*neutral,-.016,.016);
    const auto axis=tr.motion->up(center);
    const double drive=std::clamp(tr.slow*.65+tr.next_risk*.35,0.,1.);
    const double pitch1=std::clamp(g*(.16*axis[0]-.015*x[37]-.20*neutral),-.016,.016);
    const double roll1=std::clamp(g*(-.16*axis[1]-.015*x[36]),-.016,.016);
    const Response ref(q[3],bus,initial.rise,initial.path);
    // At most 13 alternatives. Sample seven sole capsules through a 48 ms
    // interval. Recompute their geometry after predicted joint deflection.
    std::array<double,12> reference{};
    double lowest=1.e9;
    const auto evaluate=[&](JointPath path,double rise,double stanceRise,double ext,
                            double roll,double pitch,int variant){
        if(variant && !(rise>=.049999 && rise<=.088001 && stanceRise<=rise))return;
        const Response motor(q[3],bus,rise,path);
        if(!motor.valid())return;
        ++tr.tested;
        const double confidence=std::clamp((load-.35)/.55,0.,1.);
        const auto lift=[&](double t,double duration,double amount){
            const auto f=basis(t-.001*bus-.018,duration);
            return confidence*(f[0].p+.72*f[1].p)*amount*.30*std::sin(.5*other[3]);
        };
        double gain=0.;
        for(int i=0;i<n;i++){
            const auto& w=cuts[i];
            const double z1=dot(w.jac,motor.at(w.t));
            // No dependence on guessed extra support to pass the old veto.
            if(z1+1.e-9<dot(w.jac,ref.at(w.t)))return;
            gain+=z1/n;
        }
        const auto frame=[&](double t){
            const auto gravity=tr.motion->up(t);
            const Vec u{gravity[0],gravity[1],gravity[2]};
            auto angles=q;
            for(int j=0;j<6;j++) angles[j]+=forecast.q(6*side+j,t);
            const auto deflection=motor.at(t);
            for(int j=0;j<3;j++)angles[sagittal[j]]+=deflection[j];
            const double deck=terrain_.deck-forecast.dz(t)-lift(t,stanceRise,ext);
            return Knot(Sole(angles,side),u,forward_at(u),lip-x[42]*t,deck,t);
        };
        double pen=0.,minZ=1.;
        auto a=frame(center-.024);
        for(int i=0;i<12;i++){
            auto b=frame(center-.024+.004*(i+1));
            const auto w=sweep(a,b,spread);
            a=b;
            const double zmin=w.capsule<0?.040:std::min(w.clearance,.040);
            if(!variant)reference[i]=zmin;
            if(zmin+.00005<reference[i])return;
            pen+=std::pow(std::max(0.,.012-zmin),2)/12.;
            minZ=std::min(minZ,zmin);
        }
        ++tr.feasible;
        const double fore=dot(forward,motor.at(center+.022));
        const double leave=dot(forward,motor.at(center+.056));
        const double lean=std::pow(axis[0]-pitch,2)+std::pow(axis[1]+roll,2);
        const double cost=pen+.28*std::pow(std::max(0.,goal_-gain-lift(center,stanceRise,ext)),2)
            +(.4+.8*drive)*std::pow(std::min(0.,fore-dx),2)+.22*leave*leave
            +.0007*lean+.002*ext*ext+.001*(pitch*pitch+roll*roll)
            +.008*std::pow(rise-initial.rise,2)+.004*std::pow(rise-stanceRise,2);
        if(!variant){ tr.initialZ=1000.*minZ;tr.ref_rise=1000.*initial.rise; }
        if(cost+1.e-10>=lowest)return;
        lowest=cost;
        best.path=path;best.gain=gain;best.fore=fore;best.rise=rise;
        tr.chosenZ=1000.*minZ;tr.variant=variant;
        tr.extension=ext;tr.rot_r=roll;tr.rot_p=pitch;tr.stance_rise=1000.*stanceRise;
    };
    const auto run=[&](double r,int offset){
        evaluate(initial.path,r,r,neutral,roll0,pitch0,offset);
        if(tr.search<2 || !eligible)return;
        const double sr=std::max(.050,r-.014);
        const double plus=std::min(.030,neutral+.008*g);
        evaluate(initial.path,r,sr,plus,roll1,pitch1,offset+1);
        evaluate(initial.path,r,r,.72*neutral,roll1,pitch1,offset+2);
        // Move the second knot towards a stronger lift, keeping the same
        // motor and velocity/acceleration envelopes for all alternatives.
        auto y=initial.path;
        for(int k=0;k<3;k++){
            double upshift=0.;
            for(int i=0;i<n;i++)upshift+=cuts[i].jac[k]/n;
            y[k+3]=std::clamp(y[k+3]+.008*upshift,
                std::max(lo[k],y[k]-.018),std::min(hi[k],y[k]+.018));
        }
        evaluate(y,r,sr,plus,roll1,pitch1,offset+3);
    };
    run(initial.rise,0);
    if(initial.rise>.05001)run(std::max(.050,initial.rise-.010),4);
    if(initial.rise<.08799)run(std::min(.088,initial.rise+.010),8);
    if(tr.variant){
        tr.model=1000.*best.gain; tr.fore=1000.*best.fore;
        for(int j=0;j<6;j++)tr.change=std::max(tr.change,float(std::abs(best.path[j]-path_[j])));
    }
}
