#pragma once
#include <chrono>
#include "../pulse_rt/mailbox.hpp"
#include "../pulse_rt/link.hpp"

namespace reach {
struct PlanJob {
    Planner planner{};
    tide::History history{};
    anchor::Body body{};
    Packet x{};
    std::array<float,29> q{},kp{},kd{};
    JointPath seed{};
    Trace trace{};
    Options options{};
    Motion result{};
    Info lip{};
    int side{};
    float eta{},lag{};
    bool sample{},bodyOption{},seedOption{};
    double micros{};
    using Clock=std::chrono::steady_clock;
    void solve() noexcept {
        const auto start=Clock::now();
        // All references are rebound inside this slot, not into the servo.
        trace.motion=&body;trace.angles=&q;trace.pGain=&kp;trace.dGain=&kd;
        options.body=bodyOption?&body:nullptr;
        options.prepared=seedOption?&seed:nullptr;
        result=planner.step(x,side,eta,lag,true,sample,lip,trace,history,options);
        trace.motion=nullptr;trace.angles=trace.pGain=trace.dGain=nullptr;
        trace.prepared=nullptr;options.body=nullptr;options.prepared=nullptr;
        micros=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    }
};

struct DispatchLog {
    int planPost{},planRead{},planAdmit{},planDrop{},planAge{},planBlocked{},feedbackOn{};
    double solveUs{},planLead{};
};

class Dispatch {
    pulse::Mailbox<PlanJob> box_;
    bool pending_{},cancelled_{};
    uint64_t sent_{};
    int expected_{},side_{};
    float eta_{};
    PlanJob::Clock::time_point start_{};
    static bool async(const std::string& s){return s=="worker" || s=="workerbase";}
public:
    const bool live,enabled,feedback;
    const int delay,lead;
    explicit Dispatch(const std::string& s):
        live(async(s)),
        enabled(live || s=="mirror" || s=="defer" || s=="advance" ||
                s=="driveonly" || s=="pulse" || s=="stall" || s=="tail"),
        feedback(s=="worker" || s=="driveonly" || s=="pulse" || s=="tail" || s=="stall"),
        delay(live?1:s=="stall"?8:s=="tail"?5:s=="mirror" || s=="driveonly"?0:3),
        lead(s=="defer" || s=="mirror" || s=="driveonly"?0:6) {
        if(live) {
            const auto* model=pact::robot.model();
            box_.start([model]{pact::robot.clone(model);});
        }
    }
    void reset() noexcept {cancelled_=pending_;}
    template<class E>
    void step(Planner& planner,const tide::History& z,const anchor::Body& body,
              const Packet& x,E& e,bool allowed,uint64_t tick,Options opt) noexcept {
        auto& log=static_cast<DispatchLog&>(e);
        log.feedbackOn=feedback;
        const bool sample=tick%10==0;
        const int hit=e.applied_hit;
        e.applied_hit=-1;
        if(pending_ && hit>=0)log.planBlocked=1;
        if(!pending_ && allowed && hit>=0){
            auto& job=*box_.writable();
            sent_=tick;expected_=planner.epoch();side_=hit;eta_=e.adaptive.eta_ms;
            job.planner=planner;job.history=z;job.body=body;job.x=x;
            job.q=*e.angles;job.kp=*e.pGain;job.kd=*e.dGain;
            job.trace=static_cast<const Trace&>(e);
            job.trace.angles=job.trace.pGain=job.trace.dGain=nullptr;
            job.trace.motion=nullptr;job.trace.prepared=nullptr;
            job.options=opt;job.bodyOption=opt.body!=nullptr;job.seedOption=opt.prepared!=nullptr;
            if(opt.prepared)job.seed=*opt.prepared;
            job.options.body=nullptr;job.options.prepared=nullptr;
            job.sample=sample;job.side=hit;job.eta=eta_;job.lip={};
            job.lag=std::min(20.f,e.lag_ms+lead);
            log.planLead=job.lag-e.lag_ms;
            log.planPost=1;pending_=true;cancelled_=false;
            start_=PlanJob::Clock::now();
            box_.post(live);
        }
        // Advance terrain, clock and any active path exactly once. No search.
        e.plan=planner.step(x,-1,0,e.lag_ms,allowed,sample,e.lip,e,z,opt);
        if(!pending_)return;
        if(tick==sent_)expected_=planner.epoch();
        const auto age=tick>=sent_ ? tick-sent_ : 0;
        const int ms=int(2*age);
        const bool conflict=e.adaptive.hit>=0 && (side_!=e.adaptive.hit ||
                       std::abs(eta_-ms-e.adaptive.eta_ms)>24.f);
        cancelled_|=!allowed || tick<sent_ || planner.epoch()!=expected_ ||
                    conflict || !(x[115]+e.actuator<60.f);
        if(!cancelled_ && age<uint64_t(delay))return;
        const auto* job=box_.read();
        if(!job)return;
        log.planAge=ms;log.planRead=1;
        if(live)log.solveUs=job->micros;
        const double wall=live?std::chrono::duration<double,std::milli>(
            PlanJob::Clock::now()-start_).count():0.;
        if(cancelled_)log.planDrop=1;
        else if(ms>10 || wall>10. || eta_-ms<40.f)log.planDrop=2;
        else if(job->result.rejected || !job->result.stage){
            log.planDrop=3;e.plan.rejected=job->result.rejected;
        } else if(e.plan.stage || !planner.adopt(job->planner))log.planDrop=4;
        else {
            log.planAdmit=1;e.plan=job->result;
            static_cast<Trace&>(e)=job->trace;
            e.chosen=eta_-ms;e.applied_hit=side_;
            e.lip=job->lip;
        }
        box_.release();pending_=false;
    }
};
} // namespace reach
