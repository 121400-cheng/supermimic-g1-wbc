        const Vec initial_up{-x[39],-x[40],-x[41]};
        const double center=.001*eta;
        const auto vertical_at=[&](double t){
            if(!mode.body)return initial_up;
            const auto a=mode.body->up(t);
            return a[2]>.64?Vec{a[0],a[1],a[2]}:initial_up;
        };
        const auto forward_at=[](Vec g){
            const double norm=std::hypot(g.z,g.y);
            return Vec{0,g.z/norm,-g.y/norm}.cross(g);
        };
        const auto up=vertical_at(center);
        const auto fw=forward_at(up);
        if(mode.body){
            tr.load_p=float(mode.body->support(1-side,center));
            tr.tilt_change=float(std::acos(std::clamp(up.dot(initial_up)/std::max(.1,std::sqrt(initial_up.dot(initial_up))),-1.,1.)));
        }
