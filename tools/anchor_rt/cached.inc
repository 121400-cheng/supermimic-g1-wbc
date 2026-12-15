    // A confirmed plan keeps the fresh IK solution in the candidate bank.
    // Bound each cached joint on the current box, preserving the two-knot
    // slew strip by non-expansiveness of scalar projection.
    if(info.prepared){
        JointPath warm=*info.prepared;
        for(int i=0;i<6;++i)warm[i]=std::clamp(warm[i],lo[i%3],hi[i%3]);
        index=12;
        evaluate(warm,fast);
        if(fast+.006<rise)evaluate(warm,rise);
    }
