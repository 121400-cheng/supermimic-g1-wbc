        // Single-support incremental rollout, subject to the original cut
        // and capsule vetoes. Preserve the nominal solution on uncertainty.
        double objective=cost, charge=0.,height=0.,base_z=0.;
        pact::Rollout response;
        if(dynamic){
            response=linear.solve(motor,bus,stanceRise,ext,roll,pitch,load);
            ++tr.projected;
            tr.maxResidual=std::max(tr.maxResidual,response.residual);
            if(!variant)baseUse=response.utilization;
            if(variant && (!(response.utilization<=std::max(1.,baseUse)) ||
                response.peak_z>.02 || response.residual>1.e-7)){
                ++tr.wrenchVeto;
                return;
            }
            double expected=0.;
            for(int i=0;i<12;i++){
                const double t=center-.022+.004*i;
                // Correct the *support* term only. Swing motor deflection
                // has already been applied to the seven swept capsules.
                const double z=predicted[i]-lift(t,stanceRise,ext)
                         +confidence*response.at(response.foot,t);
                if(!variant)contactZ[i]=z;
                if(variant && z<contactZ[i]-.00005){++tr.heightVeto;return;}
                expected+=std::pow(std::max(0.,.012-z),2)/12.;
            }
            height=1000.*confidence*response.at(response.foot,center);
            base_z=1000.*confidence*response.at(response.pelvis,center);
            const double utilization=std::min(2.,response.utilization);
            objective+=expected-pen+.55*response.peak_y*response.peak_y
                    +.000004*utilization*utilization+.00000008*response.effort;
            if(!variant)tr.refLift=base_z;
        }
        if(!variant){tr.refFore=1000.*fore;tr.refExt=ext;tr.refRoll=roll;tr.refPitch=pitch;}
        if(tr.riskOn){
            const auto estimate=pact::risk(1000.*fore,tr.drift_mm,tr.tilt_rad,tr.hazard,
                       tr.slow,tr.next_risk,tr.vx600,tr.pair_p,1000.*minZ,ext,roll,pitch,
                       stanceRise*1000.,rise*1000.);
            if(!variant)referenceRisk=estimate;
            charge=pact::penalty(estimate,referenceRisk);
            if(charge>0.)++tr.penalized;
            objective+=.00075*charge;
        }
        if(!std::isfinite(objective) || objective+1.e-10>=lowest)return;
        lowest=objective;
        tr.pelvisLift=base_z;tr.footLift=height;tr.loadRatio=response.utilization;
        tr.riskCharge=charge;tr.normalDelta=response.force;tr.supportProb=load;
        tr.capture=1000.*response.peak_y;
