// MuJoCo environment only. Two fixed overhead anchors, passive slack lines.
// No command or sensor feedback from this apparatus to the control software.
double line_anchor[2][3]{}, last_length[2]{}, tension[2]{};
double lift{}, stretch{}, point_power{}, cable_energy{}, normal_peak{};
void sling(int tick, const std::string& mode) {
    if(tick<11250 || (mode!="sling" && mode!="caught" && mode!="slack" &&
                      mode!="single" && mode!="late_loss")) return;
    double *w=d_->xfrc_applied+6*torso_id_;
    for(int j=0;j<6;++j) w[j]=0;
    stretch=lift=point_power=cable_energy=0;
    const double *origin=d_->xpos+3*torso_id_;
    const double *cm=d_->xipos+3*torso_id_;
    const double *R=d_->xmat+9*torso_id_;
    constexpr double pitch=.70, k=4200, b=185, bound=275;
    const double rest=pitch+(mode=="slack"?.12:.022);
    for(int a=0;a<2;++a) {
        const double local[]={0.,a?.105:-.105,.245};
        double link[3],r[3],x[3]; double ss=0;
        mju_mulMatVec3(x,R,local);
        for(int j=0;j<3;++j){
            x[j]+=origin[j]; r[j]=x[j]-cm[j];
            if(tick==11250)line_anchor[a][j]=x[j]+(j==2?pitch:0.);
            link[j]=line_anchor[a][j]-x[j]; ss+=link[j]*link[j];
        }
        const double length=mju_sqrt(ss);
        const double v=tick==11250 ? 0 : (length-last_length[a])/.002;
        last_length[a]=length;
        const bool unavailable=(mode=="single" && a) || (mode=="late_loss" && tick>=12800);
        const double dx=length>rest && !unavailable ? length-rest : 0;
        const double load=k*dx+b*v;
        tension[a]=dx<=0 || load<0 ? 0 : load>bound ? bound : load;
        stretch=dx>stretch?dx:stretch;
        point_power-=v*tension[a];
        cable_energy+=dx<=bound/k?.5*k*dx*dx:bound*(dx-.5*bound/k);
        double moment[3];
        for(int j=0;j<3;++j)link[j]*=tension[a]/length;
        mju_cross(moment,r,link);
        for(int j=0;j<3;++j){w[j]+=link[j];w[j+3]+=moment[j];}
        lift+=link[2];
    }
}
void contact_stats(std::ostream& out) const {
    double total=0,other=0;
    for(int j=0;j<d_->ncon;j++) {
        const auto& c=d_->contact[j];
        if(c.geom[0]<0 || c.geom[1]<0)continue;
        const int a=m_->geom_bodyid[c.geom[0]], b=m_->geom_bodyid[c.geom[1]];
        const bool wa=m_->body_weldid[a]==0, wb=m_->body_weldid[b]==0;
        if(wa==wb)continue;
        const int ground=wa?b:a;
        double result[6]{};
        mj_contactForce(m_,d_,j,result);
        total+=result[0];
        if(ground!=la_id_ && ground!=ra_id_)other+=result[0];
    }
    out<<','<<tension[0]<<','<<tension[1]<<','<<lift<<','<<stretch
       <<','<<point_power<<','<<cable_energy<<','<<total<<','<<other;
}
