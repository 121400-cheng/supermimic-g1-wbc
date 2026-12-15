            // The landing point has not been observed at reattachment.
            // Hold the current predicted offset instead of snapping to zero.
            if(transient){
                const double p=schedule[step];
                if(!bearing && p>=.55){
                    for(int i=0;i<5;i++)anchor[i]=dot(J[i],x);
                    bearing=true;
                }else if(bearing && p<.35)bearing=false;
            }
            if(bearing){
                for(int j=0;j<5;j++)rhs[j]+=anchor[j]/h;
                mju_cholSolve(lambda.data(),schur.data(),rhs.data(),L);
                result.duty+=1./Rollout::steps;
            }else{
                // No ground wrench. Retain only the imposed swing coordinates.
                mju_cholSolve(lambda.data()+5,freeBlock.data(),rhs.data()+5,3);
            }
