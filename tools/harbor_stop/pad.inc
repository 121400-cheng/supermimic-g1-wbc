// SIL only. Four points rigidly attached to a pelvic adapter meet a fixed
// rectangular cushion in world coordinates. There is no control feedback.
double pad_origin[3]{}, prev_pad[4][3]{}, support[4]{}, depth{}, slip{}, power{}, elastic{};
bool missed[4]{};
// Optional separate, fixed horizontal padded restraint on the upper trunk.
// This guide cannot supply vertical force. It requires a second attachment.
double guide_origin[2][2]{},previous[2]{},radius{},guide_force{},guide_power{},guide_energy{};
void ring(int tick,const std::string& mode,int id,double height,double gap) {
    const double point[]={0.,0.,height};
    const double *origin=d_->xpos+3*torso_id_;
    const double *center=d_->xipos+3*torso_id_;
    double x[3],r[3];
    mju_mulMatVec3(x,d_->xmat+9*torso_id_,point);
    for(int j=0;j<3;j++){
        x[j]+=origin[j];
        r[j]=x[j]-center[j];
        if(j<2){
            if(tick==11250)guide_origin[id][j]=x[j];
            x[j]-=guide_origin[id][j];
        }
    }
    const double dist=std::hypot(x[0],x[1]);
    radius=std::max(dist,radius);
    const double speed=(dist-previous[id])/.002;
    previous[id]=dist;
    const double dz=mode=="loss" && tick>=12800 ? 0. : std::max(0.,dist-gap);
    constexpr double k=3600,b=170,limit=140;
    const double load=dz>0 ? std::clamp(k*dz+b*speed,0.,limit) : 0.;
    guide_force+=load;
    if(mode=="dual")guide_power-=load*speed;
    else guide_power=-load*speed;
    guide_energy+=dz<limit/k?.5*k*dz*dz:limit*(dz-.5*limit/k);
    const double a=-load/std::max(dist,1e-9);
    double force[]={x[0]*a,x[1]*a,0.},moment[3];
    mju_cross(moment,r,force);
    double *w=d_->xfrc_applied+6*torso_id_;
    for(int j=0;j<3;++j){ w[j]+=force[j];w[j+3]+=moment[j]; }
}
void guide(int tick,const std::string& mode) {
    if(tick<11250 || mode=="seat" || mode=="missing")return;
    double *w=d_->xfrc_applied+6*torso_id_;
    for(int j=0;j<6;++j)w[j]=0;
    radius=guide_force=guide_power=guide_energy=0;
    if(mode=="dual"){
        ring(tick,mode,0,.31,.016);
        ring(tick,mode,1,0.,.016);
    } else ring(tick,mode,0,.26,.038);
}
void cushion(int tick,const std::string& mode) {
    constexpr int start=11250;
    constexpr double k=6200, b=185, peak=180, dt=.002;
    if(tick<start)return;
    guide(tick,mode);
    const double *origin=d_->xpos+3*pelvis_id_;
    const double *center=d_->xipos+3*pelvis_id_;
    const double *R=d_->xmat+9*pelvis_id_;
    double *w=d_->xfrc_applied+6*pelvis_id_;
    // impulse() has already replaced the first two components on this tick.
    for(int j=2;j<6;++j)w[j]=0;
    power=elastic=depth=slip=0;
    if(tick==start) {
        pad_origin[0]=origin[0];
        pad_origin[1]=origin[1]+(mode=="offset"?.135:0.);
        pad_origin[2]=origin[2]-.08*R[8]-.09*std::abs(R[6])-.08*std::abs(R[7])
            -(mode=="deep"?.055:.008);
    }
    for(int i=0;i<4;i++){
        const double local[]={i&1?.09:-.09,i&2?.08:-.08,-.08};
        double x[3],r[3],v[3];
        mju_mulMatVec3(x,R,local);
        for(int j=0;j<3;j++) {
            x[j]+=origin[j];
            r[j]=x[j]-center[j];
            v[j]=tick==start?0:(x[j]-prev_pad[i][j])/dt;
            prev_pad[i][j]=x[j];
        }
        // Slipping off an edge causes permanent loss of this point. A point
        // cannot re-enter from below and create stored energy.
        if(std::abs(x[0]-pad_origin[0])>.17 || std::abs(x[1]-pad_origin[1])>.16
           || mode=="missing" || (mode=="loss" && tick>=12800))missed[i]=true;
        const double dz=missed[i]?0:std::max(0.,pad_origin[2]-x[2]);
        support[i]=dz>0 ? std::clamp(k*dz-b*v[2],0.,peak) : 0;
        depth=std::max(depth,dz);
        elastic+=dz<peak/k ? .5*k*dz*dz : peak*(dz-.5*peak/k);
        const double speed=std::hypot(v[0],v[1]);
        const double drag=std::min(210.,.55*support[i]/std::max(1e-9,speed));
        double force[]={-drag*v[0],-drag*v[1],support[i]},moment[3];
        mju_cross(moment,r,force);
        slip+=drag*speed;
        for(int j=0;j<3;++j) {
            power+=force[j]*v[j]; w[j]+=force[j]; w[j+3]+=moment[j];
        }
    }
}
void cushion_stats(std::ostream& out) const {
    for(double f:support)out<<','<<f;
    out<<','<<depth<<','<<slip<<','<<power<<','<<elastic;
    out<<','<<radius<<','<<guide_force<<','<<guide_power<<','<<guide_energy;
}
