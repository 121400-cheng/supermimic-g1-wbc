// The early solve runs against a snapshot. It cannot latch a lip, modify
// transmission state, or commit a trajectory in the live controller.
class Control {
    tide::Control base_;
    tide::History z_;
    Early early_;
    Planner planner_;
    Support stance_;
    tide::Drive drive_;
    anchor::Seed seed_;
    anchor::Lag lag_;
    anchor::Body body_;
    float scheduled_{};
    const std::string mode_;
    const bool dual_,orient_,queue_;
    const Options flags_;
    static std::string name(const std::string& s){return s.substr(0,s.find('@'));}
    static bool old(const std::string& s){return name(s)=="relay" || name(s)=="tide";}
public:
    explicit Control(const std::string& s):
        base_(old(s)?s:"relay"+s.substr(s.find('@'))),mode_(name(s)),
        dual_(mode_=="confirm" || mode_=="orient" || mode_=="queue" || mode_=="anchor"),
        orient_(mode_=="orient" || mode_=="anchor"),
        queue_(mode_=="queue" || mode_=="anchor"),
        flags_{true,true,true,true,mode_!="reach"} {
        if(!old(s) && !dual_ && mode_!="short" && mode_!="reach" && mode_!="reserve")
            throw std::invalid_argument("Unknown Anchor controller");
    }
    void reset() noexcept {
        base_.reset(); z_.reset(); early_.reset(); planner_.reset(); drive_.reset(); stance_.reset();
        lag_.reset(); body_.reset(); seed_.clear(); scheduled_=0;
    }
    Effect step(const supermimic::G1LowState& s, supermimic::G1LowCmd& out,
                const supermimic::G1RealtimeController::Config& cfg, const std::array<float,999>& packet,
                uint64_t tick, uint64_t source, bool authorized) {
        const auto ref=out.q_des;
        Effect e;
        const auto baseline=base_.step(s,out,cfg,packet,tick,source,authorized);
        static_cast<span::Effect&>(e)=baseline;
        static_cast<tide::Trace&>(e)=baseline;
        const auto x=foresight::signals(s,ref,packet,tick*2000,source,
                              authorized && out.policy_seq && !out.estop_active,e.score);
        const bool allowed=e.enabled && e.near;
        e.early=early_.step(x,allowed && x[115]+e.actuator<60.f);
        e.chosen=e.adaptive.eta_ms;
        e.lag_ms=e.used_ms=e.actuator;
        if(old(mode_))return e;
        z_.update(x);
        if(orient_)body_.step(x);
        if(queue_)e.lag_ms=float(lag_.step(x,e.actuator));
        if(!(e.lag_ms>=0 && e.lag_ms<=20))throw std::runtime_error("Invalid response lag");
        if(!allowed)seed_.clear();
        const float safe_bus=std::max(e.lag_ms,e.actuator);
        const auto& hit=(!dual_ && mode_!="short" && e.adaptive.hit<0 && e.early.hit>=0)
                         ? e.early:e.adaptive;
        e.applied_hit=hit.hit;e.chosen=hit.eta_ms;
        if(hit.hit>=0)e.dz=1000.*z_.predict(hit.eta_ms*.001);
        Options opt=flags_;
        if(orient_)opt.body=&body_;
        if(dual_ && allowed && e.early.hit>=0 && e.adaptive.hit<0){
            Planner preview=planner_;
            Info lip;
            Trace draft;
            const auto m=preview.step(x,e.early.hit,e.early.eta_ms,e.lag_ms,true,tick%10==0,lip,draft,z_,opt);
            e.preview=m.rejected;
            e.preview_epoch=lip.epoch;
            seed_.clear();
            if(!m.rejected && m.stage==1 && m.millis==0){
                seed_={preview.path(),m.side,lip.epoch,tick,e.early.eta_ms};
                e.prep_mm=draft.model;
            }
        }
        if(dual_ && hit.hit>=0){
            const auto g=seed_.check(tick,hit.hit,hit.eta_ms,safe_bus,planner_.epoch(),x,e);
            e.gate=int(g);
            if(g==anchor::Gate::ready)opt.prepared=&seed_.path;
            else e.applied_hit=-1;
        }
        e.plan=planner_.step(x,e.applied_hit,hit.eta_ms,e.lag_ms,allowed,tick%10==0,e.lip,e,z_,opt);
        if(dual_ && hit.hit>=0)seed_.clear();
        const auto& m=e.plan;
        if(m.stage && m.millis==0){
            scheduled_=e.lag_ms;
            e.use_warm=e.choice%100>=12;
            e.veto=e.choice>=100;
        }
        if(m.stage)e.used_ms=scheduled_;
        const auto tau=drive_.step(x,cfg,e.used_ms,m.q,m.dq,m.ddq,allowed && m.stage);
