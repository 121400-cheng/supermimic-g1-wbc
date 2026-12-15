// Standalone Reach response probe. Output timestamps are measured from send.
#include "reach_rt/response.hpp"
#include <chrono>
#include <limits>

namespace {
using Model=reach::Response;
using Triple=Model::Angles;
using Path=Model::Path;
using Clock=std::chrono::steady_clock;
constexpr double query[]{.040,.052,.064,.076,.088,.100,.112,.124,.136,.148};
constexpr double late[]{.144,.148,.152,.156,.160,.164,.168,.172,.182,.216};
Model build(const double* row) {
    return Model(row[0],row[1],row[2],Path{row[3],row[4],row[5],row[6],row[7],row[8]});
}

bool validated() {
    const Triple zero{};
    const Triple a{-.022,.047,-.038}, b{-.029,.040,-.022};
    const Model x(.78,8.,.067,a,b);
    const Model y(.78,8.,.067,Path{-.022,.047,-.038,-.029,.040,-.022});
    const double nan=std::numeric_limits<double>::quiet_NaN();
    if(!x.valid() || !y.valid() || x(.008)!=zero || x(-.01)!=zero || x(nan)!=zero ||
       x(.501)!=zero || x(.5)!=y(.5) || x(.073)==zero) return false;
    const Model independent(.78,8.,.067,a,b);
    if(independent(.073)!=x(.073) || independent(.128)!=x(.128)) return false;
    const Model changed(.78,8.,.067,a,a);
    if(changed(.074)!=x(.074) || changed(.130)==x(.130))return false;
    const auto q=x(.072),r=x(.074),s=x(.073);
    for(int i=0;i<3;++i) if(std::abs(.5*(q[i]+r[i])-s[i])>1.e-12)return false;
    const Model none(.78,20.,.088,zero,zero);
    for(double t:query)if(none(t)!=zero)return false;
    if(Model(.7,21.,.06,a,b).valid() || Model(nan,0.,.06,a,b).valid() ||
       Model(.7,8.,.06,Triple{0,nan,0},b).valid() || Model(.7,8.,.04,a,b).valid())
        return false;
    return true;
}
}

extern "C" int predict(int n,const double* rows,int count,const double* times,double* output) {
    if(!validated())return 1;
    for(int k=0;k<n;++k) {
        const auto model=build(rows+9*k);
        if(!model.valid())return 2;
        for(int j=0;j<count;++j)for(double a:model(times[j]))*output++=a;
    }
    return 0;
}

extern "C" int benchmark(int n,const double* rows,int rounds,int expanded,double* output) {
    if(!validated())return 1;
    for(int r=-1;r<rounds;++r) for(int k=0;k<n;++k) {
        const auto t=Clock::now();
        const auto model=build(rows+9*k);
        for(double v:(expanded?late:query)) {
            const auto p=model(v);
            asm volatile("" : : "m"(p) : "memory");
        }
        const auto end=Clock::now();
        if(r>=0)*output++=std::chrono::duration_cast<std::chrono::nanoseconds>(end-t).count();
    }
    return 0;
}

// Reconstruct the sender's exact segment boundaries independently of Python.
extern "C" void dispatch(const double* p,int count,double* output) {
    for(int k=0;k<count;++k) {
        const double t=.002*k;
        const auto f=t>=p[2]+.172 ? tide::Basis{} : tide::basis(t,p[2]);
        for(int j=0;j<3;++j) {
            *output++=p[3+j]*f[0].p+p[6+j]*f[1].p;
            *output++=p[3+j]*f[0].v+p[6+j]*f[1].v;
            *output++=p[3+j]*f[0].a+p[6+j]*f[1].a;
        }
    }
}
