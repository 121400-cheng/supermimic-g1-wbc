"""Apply isolated Strata additions to the native SIL build only."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def replace(s, key, value):
    if s.count(key) != 1:
        raise ValueError("Unexpected generator hook " + key)
    return s.replace(key, value)


def generate(path):
    def read(name):
        return (path / name).read_text(encoding="utf8")

    def insert(name):
        return (HERE / name).read_text(encoding="utf8")

    plan = read("anchor_plan.hpp")
    control = read("control_reach.hpp")
    io = read("control.hpp")
    main = read("main.cpp")
    plan = replace(
        plan,
        "int choice{-1};",
        """int choice{-1};
    const anchor::Body* motion{};
    std::array<float,12> increment{};
    int search{},variant{},tested{},feasible{},use_rx{};
    double chosenZ{},initialZ{},ref_rise{},extension{},rot_r{},rot_p{},stance_rise{};
    double mix{},uncertain{};""",
    )
    plan = replace(
        plan,
        "tr.prepared=nullptr;",
        insert("search.inc") + "\n            tr.prepared=nullptr;",
    )
    control = replace(
        control,
        '#include "decision.hpp"',
        '#include "decision.hpp"\n#include "adapt.hpp"',
    )
    control = replace(
        control,
        "double extend_{},roll_{},pitch_{};",
        "double extend_{},roll_{},pitch_{},rise_{};",
    )
    control = replace(
        control,
        "if(extend_<=0)return;",
        """if(m.millis==0 && e.variant && e.search==2){
            extend_=e.extension;roll_=e.rot_r;pitch_=e.rot_p;rise_=e.stance_rise;
        }
        if(extend_<=0)return;""",
    )
    control = replace(
        control,
        "basis(.001*m.millis,.001*m.rise_ms)",
        "basis(.001*m.millis,.001*(rise_>0.?rise_:m.rise_ms))",
    )
    control = replace(
        control,
        "const bool study_,",
        """double gain_{1.},uncertainty_{};
    const bool extra_,adapt_,rx_;
    const int search_;
    const bool study_,""",
    )
    control = replace(
        control,
        'study_(mode_=="guard"',
        '''extra_(mode_=="phase" || mode_=="body" || mode_=="adapt" || mode_=="receive" || mode_=="coupled" || mode_=="strata"),
        adapt_(mode_=="adapt" || mode_=="strata"),
        rx_(mode_=="receive" || mode_=="coupled" || mode_=="strata"),
        search_(mode_=="phase" ? 1 : (mode_=="body" || mode_=="coupled" || mode_=="strata") ? 2 : 0),
        study_(extra_ || mode_=="guard"''',
    )
    control = replace(control, "guard_(study_ &&", "guard_(!extra_ && study_ &&")
    control = replace(
        control, "vision_.reset();", "gain_=1.;uncertainty_=0.;vision_.reset();"
    )
    control = replace(
        control, "if(orient_)body_.step(x);", "if(orient_ || search_)body_.step(x);"
    )
    control = replace(
        control,
        "e.plan=planner_.step(",
        """e.search=search_;
        if(search_)e.motion=&body_;
        e.use_rx=rx_;
        e.plan=planner_.step(""",
    )
    control = replace(
        control,
        "e.ordinal=choice_.number;",
        """if(m.millis==0){
                gain_=1.;uncertainty_=0.;
                if(adapt_ && choice_.number==1){
                    const auto a=strata::evaluate({e.fore,e.drift_mm,e.tilt_rad,e.hazard,
                        e.slow,e.next_risk,e.vx600,e.pair_p});
                    gain_=a.authority;uncertainty_=a.uncertainty;
                }
            }
            e.mix=gain_;e.uncertain=uncertainty_;
            e.ordinal=choice_.number;""",
    )
    control = replace(
        control, "const auto tau=e.constrained ?", "auto tau=e.constrained ?"
    )
    control = replace(
        control,
        "for(int j=0;j<12;++j){",
        """if(adapt_ && m.stage && gain_<1.){
            const auto base=drive_.step(x,cfg,e.used_ms,m.q,m.dq,m.ddq,allowed && m.stage);
            for(int j=0;j<12;++j)tau[j]=float(std::lerp(double(base[j]),double(tau[j]),gain_));
        }
        for(int j=0;j<12;++j){""",
    )
    control = replace(
        control,
        "out.q_des[j]=ref[j]+a*m.q[j];",
        "e.increment[j]=a*m.q[j];out.q_des[j]=ref[j]+e.increment[j];",
    )
    fields = "search variant tested feasible chosenZ initialZ ref_rise extension rot_r rot_p stance_rise mix uncertain use_rx".split()
    io = replace(
        io,
        '#include "control_reach.hpp"',
        '#include "control_reach.hpp"\n#include "receiver.hpp"',
    )
    io = replace(
        io,
        "pair_p,next_risk",
        "pair_p,next_risk,"
        + ",".join(fields)
        + ",send_h,send_k,send_a,packet,receiving,fresh,arrival_ms,reclip,in_h,out_h,in_k,out_k,in_a,out_a",
    )
    io = replace(
        io,
        " << e.next_risk << '\\n';",
        " << e.next_risk"
        + "".join(" << ',' << e." + f for f in fields)
        + ";\n        mark(e,out);",
    )
    io = replace(
        io,
        "    uint64_t policy_ticks() const",
        "private:\n" + insert("install.inc") + "\n    uint64_t policy_ticks() const",
    )
    io = replace(
        io,
        "reflex_.reset();",
        "reflex_.reset();receiver_.reset();slots_={};installed_=0;",
    )
    main = replace(
        main,
        "const auto& applied = rx.cmd;",
        "const auto applied = ctrl.install(rx.cmd,rx.seq,rx.sent_us,rx_now,state);",
    )
    for filename, source in (
        ("main.cpp", main),
        ("control.hpp", io),
        ("anchor_plan.hpp", plan),
        ("control_reach.hpp", control),
    ):
        (path / filename).write_bytes(source.encode())


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
