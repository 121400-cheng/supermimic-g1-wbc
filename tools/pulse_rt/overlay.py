"""Pulse instrumented SIL. Keep the preceding controllers buildable unchanged."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from tools.pact_rt.overlay import change  # noqa: E402

FIELDS = "planPost planRead planAdmit planDrop planAge planBlocked feedbackOn solveUs planLead".split()


def generate(out):
    def read(k):
        return (out / k).read_text()

    main = change(
        read("main.cpp"),
        'opt.response.starts_with("paired@")',
        'opt.response.starts_with("worker") || opt.response.starts_with("paired@")',
    )
    # Replay modes also need the same inertial model on the caller thread.
    names = ("mirror", "driveonly", "pulse", "defer", "advance", "tail", "stall")
    main = change(
        main,
        'opt.response.starts_with("paired@")',
        "".join(f'opt.response.starts_with("{n}@") || ' for n in names)
        + 'opt.response.starts_with("paired@")',
    )
    contact = change(
        read("contact.hpp"),
        "    mjData* data()",
        """    void clone(const mjModel* src){
        if(!src)throw std::runtime_error("Absent model");
        model_.reset(mj_copyModel(nullptr,src));
        if(!model_)throw std::runtime_error("Pulse model copy");
        data_.reset(mj_makeData(model_.get()));
        if(!data_)throw std::runtime_error("Pulse data");
    }
    mjData* data()""",
    )
    plan = change(
        read("anchor_plan.hpp"),
        "    int epoch() const",
        """    bool adopt(const Planner& other) noexcept {
        if(side_>=0 || other.side_<0 || other.ticks_!=1 ||
           other.epoch()!=epoch() || !terrain_.valid() || terrain_.locked())return false;
        // Preserve the current sensor history, including samples taken during search.
        terrain_.latch();
        path_=other.path_;rise_=other.rise_;gain_=other.gain_;goal_=other.goal_;
        active_=other.active_;side_=other.side_;ticks_=1;
        return true;
    }
    int epoch() const""",
    )
    plan = change(
        plan,
        '#include "./installed.hpp"',
        '#include "./installed.hpp"\n#include "../accord_timing/probe.hpp"',
    )
    mark = "if(tr.search && tr.motion && mode.place) {"
    plan = change(plan, mark, mark + "\n    accord_timing::Memo memo;int cacheHits=0;")
    plan = change(
        plan,
        """                accord::Installed installed(q[3],bus,rise,path);
                installed.configure(tr.ends,mix,scenario==1);""",
        """                const auto& installed=memo.get(q[3],bus,rise,path,tr.ends,mix,scenario,center,cacheHits);""",
    )
    ctrl = change(
        read("control_reach.hpp"),
        "namespace reach {\nstruct Effect : span::Effect, Trace {",
        '#include "../pulse_rt/dispatch.hpp"\nnamespace reach {\nstruct Effect : span::Effect, Trace, DispatchLog {',
    )
    ctrl = change(
        ctrl,
        "    const std::string mode_;",
        "    const std::string mode_; Dispatch dispatch_; pulse::Sender feedbackTx_;",
    )
    ctrl = change(ctrl, "mode_(name(s)),", "mode_(name(s)),dispatch_(mode_),")
    ctrl = ctrl.replace('||mode_=="accord"', '||mode_=="accord"||dispatch_.enabled')
    ctrl = change(
        ctrl,
        "newSender_.reset();",
        "newSender_.reset();dispatch_.reset();feedbackTx_.reset();",
    )
    mark = "e.plan=planner_.step(x,e.applied_hit,hit.eta_ms,e.lag_ms,allowed,tick%10==0,e.lip,e,z_,opt);"
    ctrl = change(
        ctrl,
        mark,
        "if(dispatch_.enabled)dispatch_.step(planner_,z_,body_,x,e,allowed,tick,opt);\n        else "
        + mark,
    )
    ctrl = change(
        ctrl,
        "const auto next=ends_?",
        """const auto next=dispatch_.feedback?feedbackTx_.step(e.increment,e.authorizedFF,m.side,int(std::lround(m.millis)),
                        int(std::lround(m.rise_ms)),shaped):ends_?""",
    )
    ctrl = change(
        ctrl,
        "if(ends_)newSender_.commit",
        "if(dispatch_.feedback)feedbackTx_.commit(installed);else if(ends_)newSender_.commit",
    )
    host = read("control.hpp")
    host = change(host, "bool peer{},ends{};", "bool peer{},ends{},feedback{};")
    host = change(
        host,
        "accord::Receiver current_;",
        "accord::Receiver current_;pulse::Receiver sensed_;",
    )
    host = host.replace("current_.reset();", "current_.reset();sensed_.reset();")
    host = change(host, "bool(e.ends)};", "bool(e.ends),bool(e.feedbackOn)};")
    host = change(
        host,
        "const auto next=p.ends?",
        """if(active && p.feedback)sensed_.observe(s.q,s.dq,original.q_des);
        const auto next=p.feedback?sensed_.step(p.bias,ff,p.side,p.elapsed,p.rise,age,fresh,active):p.ends?""",
    )
    host = change(
        host,
        "if(p.ends)current_.commit",
        "if(p.feedback)sensed_.commit(actual);else if(p.ends)current_.commit",
    )
    host = change(host, ",raw_h,raw_k", "," + ",".join(FIELDS) + ",raw_h,raw_k")
    host = change(
        host,
        " << e.predictedK;",
        " << e.predictedK" + "".join(" << ',' << e." + k for k in FIELDS) + ";",
    )
    for file, src in {
        "main.cpp": main,
        "contact.hpp": contact,
        "anchor_plan.hpp": plan,
        "control_reach.hpp": ctrl,
        "control.hpp": host,
    }.items():
        (out / file).write_bytes(src.encode())


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
