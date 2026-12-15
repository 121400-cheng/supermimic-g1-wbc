#pragma once
#include <mujoco/mujoco.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

// Standalone linearization. Only the robot inertias, kinematic tree and the
// latest sensor sample are used. No mjData, contact state or world pose from
// the plant is shared. Never call collision detection or step the scene here.
namespace pact {
class Model {
    std::unique_ptr<mjModel,decltype(&mj_deleteModel)> model_{nullptr,mj_deleteModel};
    std::unique_ptr<mjData,decltype(&mj_deleteData)> data_{nullptr,mj_deleteData};
public:
    template<class Metadata>
    void load(const char* file,const Metadata& meta){
        model_.reset(mj_loadModel(file,nullptr));
        if(!model_ || model_->nv!=35 || model_->nq!=36)throw std::runtime_error("Pact model dimensions");
        for(int i=0;i<29;i++){
            const int id=mj_name2id(model_.get(),mjOBJ_JOINT,("robot/"+meta.joint_names[i]).c_str());
            if(id<0 || model_->jnt_qposadr[id]!=7+i || model_->jnt_dofadr[id]!=6+i)
                throw std::runtime_error("Joint order");
        }
        data_.reset(mj_makeData(model_.get()));
        if(!data_)throw std::runtime_error("Pact scratch allocation");
    }
    mjData* data() const noexcept {return data_.get();}
    const mjModel* model() const noexcept {return model_.get();}
};
inline thread_local Model robot;

struct Rollout {
    static constexpr int steps=50;
    static constexpr double dt=.004;
    std::array<double,steps+1> foot{},pelvis{},lateral{};
    double utilization{},force{},peak_y{},residual{},peak_z{},effort{};
    double at(const std::array<double,steps+1>& y,double t) const noexcept {
        const double s=std::clamp(t/dt,0.,double(steps));
        const int i=std::min(steps-1,int(s));
        return std::lerp(y[i],y[i+1],s-i);
    }
};

// One implicit mass factorization per planning event, shared by every trial.
// M dv = h (tau + J' lambda) with a Kelvin-Voigt servo discretized at t+h.
// J contains 5 no-slip support coordinates (free yaw), and 3 prescribed
// swing coordinates from the sagittal actuator model.
class Linearization {
    static constexpr int N=35,L=8;
    using Joint=std::array<double,N>;
    using Constraint=std::array<double,L>;
    static constexpr double h=Rollout::dt;
    std::array<double,N*N> mass{};
    std::array<double,L*L> schur{};
    std::array<Joint,L> J{},gain{};
    Joint kp{},kd{},height{};
    int stance{},swing{};
    double weight{};
    static double dot(const Joint& a,const Joint& b) noexcept {
        return mju_dot(a.data(),b.data(),N);
    }
public:
    bool prepare(const std::array<float,29>& state,const std::array<float,29>& p,
                 const std::array<float,29>& d,int side,double gx,double gy,double gz) noexcept {
        const auto* m=robot.model();
        auto* scratch=robot.data();
        if(!m || !scratch || (side!=0 && side!=1))return false;
        double u[]{gx,gy,gz};
        if(!(mju_normalize3(u)>.7 && u[2]>.5))return false;
        double q[4];mju_quatZ2Vec(q,u);
        mju_negQuat(scratch->qpos+3,q);
        for(int i=0;i<29;i++){
            if(!(std::isfinite(state[i]) && p[i]>0 && d[i]>=0))return false;
            scratch->qpos[7+i]=state[i];kp[6+i]=p[i];kd[6+i]=d[i];
        }
        mj_kinematics(m,scratch);
        mj_comPos(m,scratch);
        mj_makeM(m,scratch);
        mj_fullM(m,scratch,mass.data());
        weight=m->body_subtreemass[m->jnt_bodyid[0]]*9.81;
        for(int i=0;i<N;i++)mass[N*i+i]+=h*(kd[i]+h*kp[i]);
        if(!(weight>0.) || mju_cholFactor(mass.data(),N,1e-10)!=N)return false;
        stance=6+6*(1-side);swing=6+6*side;
        // Center of the sole in the ankle roll frame.
        for(int foot:{0,1}){
            const int body=m->jnt_bodyid[6+6*foot];
            double point[3],local[]{.035,0,-.04};
            mju_mulMatVec3(point,scratch->xmat+9*body,local);
            mju_addTo3(point,scratch->xpos+3*body);
            double xyz[3*N],rot[3*N];
            mj_jac(m,scratch,xyz,rot,point,body);
            if(foot==side)std::copy_n(xyz+2*N,N,height.begin());
            else for(int i=0;i<5;i++)
                std::copy_n(i<3?xyz+i*N:rot+(i-3)*N,N,J[i].begin());
        }
        for(int i=0;i<3;i++){
            J[5+i].fill(0.);
            const int j=swing+tide::sagittal[i];
            J[5+i][j]=1.;
            // The capsule geometry already includes the prescribed motion.
            height[j]=0.;
        }
        for(int i=0;i<L;i++)mju_cholSolve(gain[i].data(),mass.data(),J[i].data(),N);
        for(int i=0;i<L;i++)for(int j=0;j<L;j++)schur[L*i+j]=dot(J[i],gain[j]);
        return mju_cholFactor(schur.data(),L,1e-10)==L;
    }

    template<class Response>
    Rollout solve(const Response& motor,double bus,double rise,double extension,
                  double roll,double pitch,double load) const noexcept {
        Rollout result;
        Joint v{},x{},ref{},force{},dv{};
        for(int step=1;step<=Rollout::steps;step++){
            const double time=h*step;
            const auto u=tide::basis(time-.001*bus-.004,rise);
            const double a=u[0].p+.72*u[1].p;
            ref[stance]=ref[stance+4]=.5*extension*a;
            ref[stance+3]=-extension*a;
            ref[19]=roll*a;ref[20]=pitch*a;
            for(int i=0;i<N;i++)force[i]=h*(kp[i]*(ref[i]-x[i]-h*v[i])-kd[i]*v[i]);
            mju_cholSolve(dv.data(),mass.data(),force.data(),N);
            for(int i=0;i<N;i++)v[i]+=dv[i];
            const auto command=motor.at(time);
            Constraint rhs{},lambda{};
            for(int j=0;j<L;j++){
                const double target=j<5?0.:command[j-5];
                rhs[j]=(target-dot(J[j],x))/h-dot(J[j],v);
            }
            mju_cholSolve(lambda.data(),schur.data(),rhs.data(),L);
            for(int j=0;j<L;j++)for(int i=0;i<N;i++)v[i]+=gain[j][i]*lambda[j];
            for(int i=0;i<N;i++)x[i]+=h*v[i];
            for(int j=0;j<L;j++){
                const double error=dot(J[j],x)-(j<5?0.:command[j-5]);
                result.residual=std::max(result.residual,std::abs(error));
            }
            // Incremental wrench on a nominally centered preload. Fixed
            // margins are design assumptions, never measured contact forces.
            const double fz=weight*std::clamp(load,.1,1.)+lambda[2]/h;
            const double normal=std::max(1.,fz);
            const double ratio=std::max({std::hypot(lambda[0],lambda[1])/(.45*h*normal),
                std::abs(lambda[3])/(.030*h*normal),std::abs(lambda[4])/(.070*h*normal),
                fz>0.?0.:10.});
            result.force=std::max(result.force,std::abs(lambda[2])/h);
            result.utilization=std::max(result.utilization,ratio);
            result.foot[step]=dot(height,x);result.pelvis[step]=x[2];
            result.lateral[step]=x[1];
            result.peak_y=std::max(result.peak_y,std::abs(x[1]+.18*v[1]));
            result.peak_z=std::max(result.peak_z,std::abs(x[2]));
            for(int i=6;i<N;i++){
                const double tau=kp[i]*(ref[i]-x[i])-kd[i]*v[i];
                result.effort+=h*tau*tau;
            }
        }
        return result;
    }
};
} // namespace pact
