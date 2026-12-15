#pragma once
#include <memory>
#include <sys/socket.h>

namespace split_sil {
// ORT can keep a process-wide background thread alive after releasing its
// environment. Run just the stateless obs -> action calls out of process
// BEFORE the split. All policy/sensor history stays inside the simulator.
class PrefixRunner final : public supermimic::PolicyRunner {
    using Session=supermimic::OnnxPolicyRunner;
    std::string path_;
    std::unique_ptr<Session> local_;
    int sock_{-1}, dim_{};
    pid_t worker_{-1};
    std::size_t replies_{};

    static bool io(int fd,void* buffer,std::size_t bytes,bool send) {
        auto* p=static_cast<char*>(buffer);
        while (bytes) {
            const auto n=send ? ::send(fd,p,bytes,MSG_NOSIGNAL) : ::recv(fd,p,bytes,0);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) return false;
            p+=n;
            bytes-=std::size_t(n);
        }
        return true;
    }
    static int serve(int fd,const std::string& path) {
        Session model(path,1);
        int dim=model.input_dim();
        if (!io(fd,&dim,sizeof(dim),true)) return 1;
        std::vector<float> input(dim);
        std::array<float,supermimic::kNumJoints> output{};
        std::size_t calls=0;
        for (;;) {
            unsigned char op{};
            if(!io(fd,&op,1,false)) return 2;
            if(!op) return io(fd,&calls,sizeof(calls),true)?0:3;
            if(op!=1 || !io(fd,input.data(),sizeof(float)*input.size(),false)) return 4;
            model.infer(input.data(),dim,output.data());
            if(!io(fd,output.data(),sizeof(output),true)) return 5;
            ++calls;
        }
    }
    void join() noexcept {
        if(sock_>=0) {::close(sock_);sock_=-1;}
        if(worker_>0) {
            int status=0;
            pid_t p;
            do { p=::waitpid(worker_,&status,0); } while(p<0 && errno==EINTR);
            worker_=(p==worker_ && WIFEXITED(status) && WEXITSTATUS(status)==0)?-1:0;
        }
    }
public:
    PrefixRunner(const std::string& path,int threads):path_(path) {
        if(!std::getenv("G1_HARBOR_FORK")) {
            local_=std::make_unique<Session>(path,threads);
            dim_=local_->input_dim();
            return;
        }
        const auto tasks=fs::directory_iterator("/proc/self/task");
        if(std::distance(tasks,fs::directory_iterator{})!=1)
            throw std::runtime_error("Prefix worker requires one task");
        int pair[2]{};
        if(::socketpair(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0,pair))
            throw std::runtime_error("Local socketpair");
        const auto parent=::getpid();
        worker_=::fork();
        if(worker_==0) {
            ::close(pair[0]);
            if (::prctl(PR_SET_PDEATHSIG,SIGKILL) || ::getppid()!=parent) ::_exit(75);
            try { ::_exit(serve(pair[1],path)); } catch(...) { ::_exit(76); }
        }
        ::close(pair[1]);
        sock_=pair[0];
        if(worker_<0 || !io(sock_,&dim_,sizeof(dim_),false) || dim_!=supermimic::kFusionInputDim) {
            join();
            throw std::runtime_error("Prefix inference unavailable");
        }
    }
    ~PrefixRunner() override {join();}
    int input_dim() const noexcept override {return dim_;}
    const std::string& ort_version() const {return local_->ort_version();}
    double infer(const float* obs,int dim,float* action) override {
        if(local_) return local_->infer(obs,dim,action);
        unsigned char op=1;
        if(dim!=dim_ || !io(sock_,&op,1,true) ||
           !io(sock_,const_cast<float*>(obs),sizeof(float)*dim,true) ||
           !io(sock_,action,sizeof(float)*supermimic::kNumJoints,false))
            throw std::runtime_error("Incomplete prefix inference");
        ++replies_;
        return 0.; // The fixed-clock controller never consults inference CPU time.
    }
    void quiesce() {
        unsigned char op=0;
        std::size_t calls=0;
        const bool ack=io(sock_,&op,1,true) && io(sock_,&calls,sizeof(calls),false);
        join();
        if(!ack || !replies_ || calls!=replies_ || worker_!=-1)
            throw std::runtime_error("Inference still pending");
    }
    std::size_t replies() const {return replies_;}
    void resume() {
        if(sock_!=-1 || worker_!=-1 || local_) throw std::logic_error("Pending session");
        local_=std::make_unique<Session>(path_,1);
        if(local_->input_dim()!=dim_) throw std::logic_error("Observation dimension drift");
    }
};
} // namespace split_sil
