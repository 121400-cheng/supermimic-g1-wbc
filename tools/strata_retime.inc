    // A rise-time change shifts the motor response. Refit the two angular
    // knots at each trial time instead of keeping their amplitudes fixed.
    if(tr.search==2) {
        int variant=20;
        for(int shift:{-6,-2,2,6}){
            variant+=4;
            const double r=initial.rise+shift*.001;
            if(r<.049999 || r>.088001)continue;
            const double sr=std::max(.050,r-.014);
            const double plus=std::min(.030,neutral+.008*g);
            auto y=initial.path;
            // Track the same physical witness times. Project each local step
            // back into both the joint box and the 18 mrad knot slew strip.
            for(int it=0;it<3;it++){
                const Response trial(q[3],bus,r,y);
                if(!trial.valid())break;
                JointPath step{};
                for(int i=0;i<n;i++){
                    const auto& w=cuts[i];
                    const double base=dot(w.jac,ref.at(w.t));
                    const double miss=std::max(0.,base+.00035-dot(w.jac,trial.at(w.t)));
                    const auto f=basis(w.t-.001*bus-.016,r);
                    const double den=.002+dot(w.jac,w.jac)*(f[0].p*f[0].p+f[1].p*f[1].p);
                    for(int k=0;k<6;k++)
                        step[k]+=1.25*w.jac[k%3]*f[k/3].p*miss/(n*den);
                }
                for(int k=0;k<6;k++)y[k]=std::clamp(y[k]+step[k],
                        std::max(lo[k%3],initial.path[k]-.010),
                        std::min(hi[k%3],initial.path[k]+.010));
                for(int k=0;k<3;k++){
                    const double diff=y[k+3]-y[k];
                    const double over=.5*(diff-std::clamp(diff,-.018,.018));
                    y[k]+=over;y[k+3]-=over;
                }
            }
            evaluate(y,r,sr,plus,roll1,pitch1,variant+1);
            evaluate(y,r,r,.72*neutral,roll1,pitch1,variant+2);
        }
    }
