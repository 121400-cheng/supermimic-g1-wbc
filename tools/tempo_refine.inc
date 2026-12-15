// Post-selection exploration. Keep the rise time, joint box and knot slew.
// Never give up modeled clearance on a binding witness. Retain every original cut.
if (mode.place && tr.progress>0. && best.fore<-.0003) {
    const Triple axis=mid.jacobian(midfoot,fw);
    const Response base(q[3],bus,best.rise,best.path);
    const auto at=center+.022;
    const auto start=dot(axis,base.at(at));
    const double desired=std::min(.004,-start)*tr.progress;
    const auto original=best.path;
    auto candidate=original;
    double peak=0.;
    std::array<JointPath,8> jac{};
    // Local directional derivative through the same short actuator rollout.
    for(int k=0;k<6;k++){
        auto near=original;
        near[k]+=.0001;
        const Response shifted(q[3],bus,best.rise,near);
        const double grad=(dot(axis,shifted.at(at))-start)/.0001;
        for(int i=0;i<n;i++){
            const auto& w=cuts[i];
            jac[i][k]=dot(w.jac,shifted.at(w.t))/.0001-dot(w.jac,base.at(w.t))/.0001;
        }
        candidate[k]=grad;
        peak+=grad*grad;
    }
    if(peak>1e-8){
        for(int k=0;k<6;k++){
            const double add=std::clamp(candidate[k]*desired/(peak+.025),-.006,.006);
            candidate[k]=std::clamp(original[k]+add,lo[k%3],hi[k%3]);
        }
        // Project the desired change into the intersection of the local
        // clearance half-spaces, leaving 5 micrometres for linearization.
        for(int it=0;it<12;it++){
            for(int i=0;i<n;i++){
                double norm=1e-12,gain=0.;
                for(int j=0;j<6;j++){
                    norm+=jac[i][j]*jac[i][j];
                    gain+=jac[i][j]*(candidate[j]-original[j]);
                }
                for(int j=0;j<6;j++)
                    candidate[j]+=jac[i][j]*std::max(0.,.000005-gain)/norm;
            }
            for(int j=0;j<6;j++)candidate[j]=std::clamp(candidate[j],
                std::max(lo[j%3],original[j]-.006),std::min(hi[j%3],original[j]+.006));
        for(int j=0;j<3;j++){
            const double step=candidate[j+3]-candidate[j];
            if(std::abs(step)>.018)candidate[j+3]=candidate[j]+std::copysign(.018,step);
        }
        }
        // Test exact local responses, including stream timing, after projection.
        for(double scale:{1.,.5,.25,.125}){
            auto next=original;
            for(int k=0;k<6;k++) next[k]=std::lerp(next[k],candidate[k],scale);
            const Response test(q[3],bus,best.rise,next);
            if(!test.valid())continue;
            const double dx=dot(axis,test.at(at));
            if(!(dx>start+.00005 && dx<=.001))continue;
            bool safe=true;
            double sum=0.,loss=0.;
            for(int i=0;i<n;i++){
                const double high=dot(cuts[i].jac,base.at(cuts[i].t));
                const double value=dot(cuts[i].jac,test.at(cuts[i].t));
                if(value+1e-10<high)safe=false;
                loss=std::max(loss,high-value);
                sum+=value/n;
            }
            if(!safe)continue;
            best.path=next; best.fore=dx; best.gain=sum;
            tr.fore=1000.*dx;tr.model=1000.*sum;
            tr.refine_mm=1000.*(dx-start);tr.loss_mm=1000.*loss;
            break;
        }
    }
}
