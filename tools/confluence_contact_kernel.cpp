// C++20 inference for the frozen low-variance branch only. Shadow module, no motor IO.
#include <algorithm>
#include <cmath>

namespace {
constexpr int features=61, n=100;
inline float silu(float x) { return x/(1.f+std::exp(-std::clamp(x,-60.f,60.f))); }

template<int H,int W>
const float* layer(const float* weights,const float* input,float* out,bool activation){
    const auto* bias=weights+W*H;
    for(int r=0;r<H;++r){
        float y=0;
        for(int j=0;j<W;++j)y+=input[j]*weights[r*W+j];
        y+=bias[r];
        out[r]=activation?silu(y):y;
    }
    return bias+H;
}

double bus(const float* pack, const float* input){
    double value=0.;
    for(int i=0;i<2;++i){
        float h1[48],h2[24],out[6];
        pack=layer<48,features>(pack,input,h1,true);
        pack=layer<24,48>(pack,h1,h2,true);
        pack=layer<6,24>(pack,h2,out,false);
        double denom=1.;
        for(int m=0;m<3;++m)denom+=std::exp(double(out[m])-out[3]);
        value+=.5/denom;
    }
    return value;
}

// bank[i] contains 17 launch covariates, the path prior and 100 binary
// double-support labels. Other Pulse outputs are unused in the blend.
bool launch(const double* bank,int rows,double h,const double* scale,const double* x,double* prior){
    std::fill_n(prior,n,0.);
    double total=0.;
    for(int i=0;i<rows;++i,bank+=118){
        double d=0.;
        for(int j=0;j<17;++j){
            double q=std::clamp((x[j]-bank[j])/scale[j],-3.,3.);
            d+=q*q;
        }
        double mass=bank[17]*std::exp(-.5*d/(17.*h*h));
        total+=mass;
        for(int k=0;k<n;++k)prior[k]+=mass*bank[18+k];
    }
    if(!(total>0. && std::isfinite(total)))return false;
    for(int k=0;k<n;++k)prior[k]/=total;
    return true;
}
}

// Fixed-size memory is allocated by the typed Python wrapper. x, bank and weights
// are immutable, z contains only the contiguous prefix through current local tick.
extern "C" int step(int tick, const double* scales,const double* bank,int rows,double h,
                    const float* weights,const double* x,const double* z,double* prior,
                    const double* cut,int* issue,int* advisory,int* review){
    if(tick<0 || tick>95 || rows<1 || !(h>0.))return -1;
    const auto* centre=scales+17;
    const auto* shift=scales+34;
    const auto* size=scales+47;
    if(tick==0&&!launch(bank,rows,h,scales,x,prior))return -2;
    float a[features];
    for(int j=0;j<17;++j)a[j]=float(std::clamp((x[j]-centre[j])/scales[j],-4.,4.));
    int pos=22;
    for(int tap : {0,5,12}){
        auto* v=z+13*std::max(0,tick-tap);
        for(int j=0;j<13;++j)a[pos++]=float(std::clamp((v[j]-shift[j])/size[j],-4.,4.));
    }
    const int leads[]={0,10,5};
    for(int s=tick?1:0;s<3;++s){
        int end=s==0?n:tick+leads[s];
        if(end>n)continue;
        for(int t=tick?end:1;t<=end;++t){
            double phase=(2*t-x[0])/30.;
            a[17]=float(std::clamp(phase,-4.,4.));
            a[18]=float(std::tanh(2*phase));
            a[19]=float((t-50)/25.);
            a[20]=float(std::min(4.,(t-tick)/10.));
            a[21]=std::min(1.f,a[20]);
            double p=.25*prior[t-1]+.75*bus(weights,a);
            if(!std::isfinite(p))return -3;
            if(issue[t-1]<0 && p>=cut[s])issue[t-1]=2*tick;
            if(s==0)advisory[t-1]=p>=cut[3];
            if(s==2)review[t-1]=p>=cut[4];
        }
    }
    return 0;
}
