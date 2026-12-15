            // Experimental Reach variant. Compare against the exact Early
            // solution at the same state, before stance or waist corrections.
            if(mode.coordinate && mode.place){
                Trace other_trace;
                const auto vertical=select(path_,lo,hi,cuts,n,q[3],bus,rise_,center,goal_,
                                           mid.jacobian(midfoot,fw),0.,false,other_trace);
                if(vertical.index<0)return 3;
                const Response ahead(q[3],bus,best.rise,best.path);
                const Response high(q[3],bus,vertical.rise,vertical.path);
                if(!ahead.valid() || !high.valid())return 3;
                for(int i=0;i<n;i++){
                    const auto& w=cuts[i];
                    if(dot(w.jac,ahead.at(w.t))+.0005 < dot(w.jac,high.at(w.t))){
                        best=vertical;
                        tr.choice=100+vertical.index;  // explicit veto marker
                        tr.model=other_trace.model;
                        tr.fore=other_trace.fore;
                        tr.change=other_trace.change;
                        break;
                    }
                }
            }
