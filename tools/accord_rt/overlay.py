"""Build only the Accord SIL overlay, retaining the frozen Pact and Release comparators."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PATCH = HERE.parent / "pact_release.inc"
sys.path.insert(0, str(HERE.parent.parent))
from tools.pact_rt.overlay import change  # noqa: E402


def installed():
    # Share the plant integration, coupled inertia, interpolator and clock
    # of the historical response. Replace only the packet and torque law.
    src = (HERE.parent / "reach_rt/response.hpp").read_text()
    src = src.replace("namespace reach", "namespace accord").replace(
        "Response", "Installed"
    )
    src = change(
        src,
        "namespace accord {",
        """#include "../landing_rt/inverse.hpp"
#include "../strata_rt/receiver.hpp"
#include "../strata_rt/adapt.hpp"
#include "../accord_rt/link.hpp"
namespace accord {""",
    )
    src = change(
        src,
        "    void linearize()",
        """    mutable landing::Drive inverseDrive_{};
    mutable accord::Sender tx_{};
    mutable accord::Receiver rx_{};
    mutable strata::Receiver legacy_{};
    mutable std::array<float,12> position_{},sent_{};
    mutable Angles previous_{};
    mutable std::array<double,251> kneeFF_{};
    mutable double loss_{},peak_{};
    bool dual_{},stress_{};
    double mix_{};
public:
    void configure(bool dual,double mix,bool stress) noexcept {
        dual_=dual;mix_=mix;stress_=stress;
    }
    double loss() const noexcept {return loss_/(4.*std::max(1,tick_));}
    double peak() const noexcept {return peak_;}
    double kneeAt(double t) const noexcept {
        const int index=int(std::lround((t-.001*bus_)/dt));
        return index>=0 && index<tick_ ? kneeFF_[index] : 0.;
    }
private:
    void linearize()""",
    )
    return change(
        src,
        "        const auto tau=drive_.step(x,cfg,float(bus_),q,dq,ddq,true);",
        (HERE / "install.inc").read_text(),
    )


def generate(runner):
    header = runner / "contact.hpp"
    h = (HERE.parent / "pact_rt/contact.hpp").read_text()
    h = change(h, "double utilization{}", "double duty{},utilization{}")
    h = change(
        h,
        "    bool prepare(",
        "    std::array<double,51> schedule{}; std::array<double,9> freeBlock{};\n    bool prepare(",
    )
    h = change(
        h,
        "return mju_cholFactor(schur.data()",
        """for(int i=0;i<3;i++)for(int j=0;j<3;j++)freeBlock[i*3+j]=schur[(i+5)*L+j+5];
    if(mju_cholFactor(freeBlock.data(),3,1e-10)!=3)return false;
    return mju_cholFactor(schur.data()""",
    )
    h = change(
        h, "double pitch,double load)", "double pitch,double load,bool transient)"
    )
    h = change(
        h,
        "Rollout result;",
        "Rollout result; Constraint anchor{};bool bearing=!transient || schedule[0]>=.50;",
    )
    h = change(
        h,
        "mju_cholSolve(lambda.data(),schur.data(),rhs.data(),L);",
        PATCH.read_text(),
    )
    h = change(
        h,
        "const double error=dot(J[j],x)-(j<5?0.:command[j-5]);",
        "if(j<5 && !bearing){continue;} const double error=dot(J[j],x)-(j<5?anchor[j]:command[j-5]);",
    )
    plan = runner / "anchor_plan.hpp"
    p = change(plan.read_text(), '#include "contact.hpp"', '#include "./contact.hpp"')
    p = change(p, "int txActive{},", "bool transient{};int txActive{},")
    p = change(
        p,
        "pact::Linearization linear;",
        """pact::Linearization linear;
    for(int i=0;i<=50;i++)linear.schedule[i]=tr.motion->support(1-side,.004*i);""",
    )
    p = change(p, "ext,roll,pitch,load);", "ext,roll,pitch,load,tr.transient);")
    p = change(p, "tr.rot_r,tr.rot_p,load);", "tr.rot_r,tr.rot_p,load,true);")
    p = change(p, "1000.*std::clamp((load-.35)/.55,0.,1.)*test.at", "1000.*test.at")
    p = change(p, "tr.shadowForce=test.force;", "tr.shadowForce=test.duty;")
    p = p.replace("confidence*response.at", "(tr.transient?1.:confidence)*response.at")
    cfile = runner / "control_reach.hpp"
    c = change(
        cfile.read_text(),
        'whole_(mode_=="contact"',
        'whole_(mode_=="release" || mode_=="contact"',
    )
    c = change(
        c, "e.wrenchOn=whole_;", 'e.transient=mode_=="release";e.wrenchOn=whole_;'
    )
    main = runner / "main.cpp"
    m = change(
        main.read_text(),
        'if(opt.response.starts_with("strata@")',
        'if(opt.response.starts_with("release@") || opt.response.starts_with("strata@")',
    )

    io = runner / "control.hpp"
    v = io.read_text()
    p = change(
        p,
        '#include "./contact.hpp"',
        '#include "./contact.hpp"\n#include "./installed.hpp"',
    )
    fields = "installOn ends firstPlan installSolves installVeto fitError fitPeak fitCost fitDuty predictedK".split()
    p = change(
        p,
        "bool transient{};",
        """bool transient{};
    int installOn{},ends{},firstPlan{},installSolves{},installVeto{};
    double fitError{},fitPeak{},fitCost{},fitDuty{},predictedK{};""",
    )
    p = change(
        p,
        "pact::Estimate referenceRisk{};",
        "pact::Estimate referenceRisk{}; double witness[2][12]{};",
    )
    p = change(
        p,
        "        if(tr.riskOn){",
        (HERE / "score.inc").read_text() + "        if(tr.riskOn){",
    )
    p = change(
        p,
        "        lowest=objective;",
        """        lowest=objective;
        tr.fitError=1000.*std::sqrt(fit);tr.fitPeak=peak;tr.fitCost=robust;tr.fitDuty=duty;tr.predictedK=ffAt;""",
    )
    m = change(
        m,
        'if(opt.response.starts_with("release@")',
        'if(opt.response.starts_with("paired@") || opt.response.starts_with("forecast@") || opt.response.starts_with("accord@") || opt.response.starts_with("release@")',
    )
    c = change(
        c,
        "pact::Sender sender_;",
        "pact::Sender sender_; accord::Sender newSender_; const bool ends_,predict_;",
    )
    c = change(
        c,
        'whole_(mode_=="release"',
        'ends_(mode_=="paired"||mode_=="accord"),predict_(mode_=="forecast"||mode_=="accord"),whole_(ends_||predict_||mode_=="release"',
    )
    c = change(c, 'tx_(mode_=="send"', 'tx_(ends_ || mode_=="send"')
    c = change(c, 'newRx_(mode_=="listen"', 'newRx_(ends_ || mode_=="listen"')
    c = change(
        c,
        'e.transient=mode_=="release";',
        'e.installOn=predict_;e.firstPlan=choice_.number==0;e.ends=ends_;e.transient=ends_||predict_||mode_=="release";',
    )
    c = change(c, "sender_.reset();", "sender_.reset();newSender_.reset();")
    token = "sender_.step(e.increment,e.authorizedFF,m.side,int(std::lround(m.millis)),"
    i = c.index(token)
    call = c[i : c.index(";", i)]
    c = change(c, call, "ends_?" + call.replace("sender_", "newSender_") + ":" + call)
    c = change(
        c,
        "sender_.commit(installed);",
        "if(ends_)newSender_.commit(installed);else sender_.commit(installed);",
    )
    v = change(v, "bool peer{};", "bool peer{},ends{};")
    v = change(v, "bool(e.newRx)};", "bool(e.newRx),bool(e.ends)};")
    v = change(
        v, "pact::Receiver peer_;", "pact::Receiver peer_;accord::Receiver current_;"
    )
    v = v.replace("peer_.reset();", "current_.reset();peer_.reset();")
    v = change(
        v,
        "const auto next=p.peer?",
        "const auto next=p.ends?current_.step(p.bias,ff,p.side,p.elapsed,p.rise,age,fresh,active):p.peer?",
    )
    v = change(
        v,
        "if(p.peer)peer_.commit(actual);",
        "if(p.ends)current_.commit(actual);else if(p.peer)peer_.commit(actual);",
    )
    v = change(v, ",raw_h,raw_k", "," + ",".join(fields) + ",raw_h,raw_k")
    v = change(
        v,
        " << e.shadowValid;",
        " << e.shadowValid" + "".join(" << ',' << e." + k for k in fields) + ";",
    )
    v = change(v, ",send_a,packet", ",send_a,cmdH,cmdK,cmdA,packet")
    v = change(v, ",in_a,out_a", ",in_a,out_a,installedH,installedK,installedA")
    v = change(
        v,
        "(m.stage?out.tau_ff[6*m.side+j]:0.f);",
        """(m.stage?out.tau_ff[6*m.side+j]:0.f);
        for(int j:{0,3,4})log_<<','<<(m.stage?out.q_des[6*m.side+j]:0.f);""",
    )
    v = change(
        v,
        "log_<<','<<ff[i]<<','<<result.tau_ff[i];\n        }",
        """log_<<','<<ff[i]<<','<<result.tau_ff[i];
        }
        for(int j:{0,3,4})log_<<','<<(active?result.q_des[6*p.side+j]:0.f);""",
    )
    for path, text in (
        (header, h),
        (plan, p),
        (cfile, c),
        (main, m),
        (io, v),
        (runner / "installed.hpp", installed()),
    ):
        path.write_bytes(text.encode())


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
