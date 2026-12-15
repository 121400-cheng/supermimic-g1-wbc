#pragma once
// Instrumentation only for the generated fixed-clock SIL. All I/O is local.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>
#include <mujoco/mujoco.h>

namespace response {
inline std::array<std::array<double,18>,29> joints{};
constexpr int width=40;
struct Tape {
    std::ofstream stream;
    int start{}, fd{-1};
    bool remote{}, child{};
    std::vector<double> row;
    ~Tape(){ if(fd>=0) ::close(fd); }
    void begin(const std::filesystem::path& dir,bool is_child,int seed) {
        start=seed==966326 ? 2202 : 2112;
        child=is_child;
        auto file=(child?dir/"child":dir)/"response.bin";
        if(std::filesystem::exists(file)) throw std::runtime_error("Existing tape");
        stream.exceptions(std::ios::badbit|std::ios::failbit);
        stream.open(file,std::ios::binary);
        remote=std::getenv("HARBOR_LOCAL_PHYSICS")!=nullptr;
    }
    bool keep(int k) const {
        return stream.is_open() && ((k>=920 && k<1000) || (k>=start && k<start+width));
    }
    void connect_peer() {
        const char* path=std::getenv("HARBOR_LOCAL_PHYSICS");
        sockaddr_un address{};
        address.sun_family=AF_UNIX;
        if(!path || std::strlen(path)>=sizeof(address.sun_path) ||
           std::strncmp(path,"/dev/shm/g1-response-",21)!=0)
            throw std::runtime_error("Invalid local endpoint");
        std::strcpy(address.sun_path,path);
        fd=::socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0);
        if(fd<0 || ::connect(fd,reinterpret_cast<sockaddr*>(&address),sizeof(address)))
            throw std::runtime_error("No local physics worker");
        timeval deadline{90,0};
        if(setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&deadline,sizeof(deadline))!=0)
            throw std::runtime_error("Cannot set deadline");
    }
    void append(const double* x,int n){ row.insert(row.end(),x,x+n); }
    void prepare(int k,const mjModel* m,const mjData* d,double packet,double sent,double source,
                 double policy,bool stop) {
        if(!keep(k))return;
        if(m->na || m->nv!=35 || m->nq!=36 || m->nu!=29 || m->nmocap ||
           m->nplugin || std::abs(d->time-k*.002)>1e-9)
            throw std::runtime_error("Unknown physics inputs");
        for(int i=0;i<6*m->nbody;++i)
            if(d->xfrc_applied[i]!=0) throw std::runtime_error("External load");
        row={double(k),packet,sent,source,policy,double(stop),double(child),d->time};
        append(d->qpos,36);append(d->qvel,35);append(d->qacc_warmstart,35);
        append(d->ctrl,29);append(d->qfrc_applied,35);
        for(const auto& joint:joints)append(joint.data(),18);
    }
    void exchange(const mjModel* m,mjData* d) {
        if(fd<0)connect_peer();
        constexpr size_t request=178*sizeof(double);
        if(::send(fd,row.data(),request,MSG_NOSIGNAL)!=ssize_t(request))
            throw std::runtime_error("Incomplete local request");
        std::array<double,72> reply{};
        if(::recv(fd,reply.data(),sizeof(reply),MSG_WAITALL)!=ssize_t(sizeof(reply)) ||
           reply[0]!=row[0]) throw std::runtime_error("Missing physics response");
        for(double v:reply) if(!std::isfinite(v))throw std::runtime_error("Nonfinite state");
        std::copy_n(reply.data()+1,36,d->qpos);
        std::copy_n(reply.data()+37,35,d->qvel);
        d->time+=m->opt.timestep;
        mj_forward(m,d);
    }
    void finish(int k,const mjData* d) {
        if(!keep(k))return;
        append(d->qpos,36);append(d->qvel,35);append(d->actuator_force,29);
        if(row.size()!=800)throw std::runtime_error("Unexpected tape layout");
        stream.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(double));
    }
};
}
