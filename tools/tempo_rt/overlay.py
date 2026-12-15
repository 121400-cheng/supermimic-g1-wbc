"""Instrument only the newly generated Landing headers, with single-match guards."""

from pathlib import Path
import sys


def replace(s, key, value):
    if s.count(key) != 1:
        raise ValueError("Expected one hook: " + key)
    return s.replace(key, value)


def generate(path):
    def read(name):
        return (path / name).read_text(encoding="utf8")

    plan = read("anchor_plan.hpp")
    control = read("control_reach.hpp")
    io = read("control.hpp")

    plan = replace(
        plan,
        "int choice{-1};",
        """int choice{-1};
    int ordinal{},held{},constrained{};
    double progress{},dx900{},vx600{},slow{},pair_p{},next_risk{};""",
    )
    plan = replace(
        plan,
        "if(placement && info.caution>0.){",
        """if(placement && info.progress>0.){
            // Penalize more rearward sole motion only when predicted to slow.
            // The full vertical-only comparison still has the final veto.
            cost+=info.progress*(.85*std::pow(std::min(0.,dx),2)
                                +.30*std::pow(std::min(0.,leave),2));
        }
        if(placement && info.caution>0.){""",
    )
    control = replace(
        control,
        '#include "admission.hpp"',
        """#include "admission.hpp"
#include "decision.hpp"
#include "drive.hpp"
#include "forecast.hpp" """,
    )
    control = replace(
        control,
        "landing::Drive inverse_;",
        """landing::Drive inverse_;
    tempo::Forecast vision_;
    tempo::Drive smooth_;
    tempo::Choice choice_;
    const bool study_, guard_, pace_, limit_;""",
    )
    control = replace(
        control,
        'recover_(mode_=="rescue"',
        """study_(mode_=="guard" || mode_=="smooth" || mode_=="blend" || mode_=="pace" || mode_=="tempo"),
        guard_(study_ && mode_!="smooth"), pace_(mode_=="pace" || mode_=="tempo"),
        limit_(mode_=="smooth" || mode_=="blend" || mode_=="tempo"),
        recover_(study_ || mode_=="rescue" """,
    )
    control = replace(
        control, 'risk_(mode_=="balance"', 'risk_(study_ || mode_=="balance"'
    )
    control = replace(
        control,
        "forecast_.reset();",
        "vision_.reset(); smooth_.reset(); choice_={}; forecast_.reset();",
    )
    control = replace(
        control,
        "forecast_.step(x);",
        """forecast_.step(x);
        if(study_){
            vision_.step(x);
            if(e.adaptive.hit>=0){
                const double eta=e.adaptive.eta_ms;
                const auto mid=vision_.predict((eta+600.)*.001);
                const auto far=vision_.predict((eta+900.)*.001);
                e.dx900=far.dx_m; e.vx600=mid.vx_mps; e.slow=mid.slow;
                e.pair_p=mid.support; e.next_risk=far.risk;
                if(pace_)e.progress=tempo::cost(mid,far);
            }
        }""",
    )
    control = replace(
        control,
        "e.compensated=use_inverse_ && allowed && m.stage;",
        """if(study_ && m.stage){
            if(m.millis==0){
                choice_.start(guard_,limit_,e.fore,e.drift_mm,e.tilt_rad,e.hazard);
                inverse_.reset(); smooth_.reset(); drive_.reset();
            }
            e.ordinal=choice_.number;
            e.held=choice_.hold;
            e.constrained=choice_.limited;
        }
        e.compensated=(use_inverse_ || (study_ && !e.held)) && allowed && m.stage;""",
    )
    control = replace(
        control,
        "const auto tau=use_inverse_ ?",
        """const auto tau=e.constrained ?
            smooth_.step(x,cfg,e.actuator,m.q,m.dq,m.ddq,allowed && m.stage,planner_.path(),m.rise_ms,m.millis)
            : (use_inverse_ || (study_ && !e.held)) ?""",
    )
    fields = "ordinal held constrained progress dx900 vx600 slow pair_p next_risk".split()
    io = replace(
        io, "drift_mm,tilt_rad,hazard", "drift_mm,tilt_rad,hazard," + ",".join(fields)
    )
    io = replace(
        io,
        " << e.hazard <<",
        " << e.hazard" + "".join(" << ',' << e." + name for name in fields) + " <<",
    )
    for f, text in [
        ("control.hpp", io),
        ("control_reach.hpp", control),
        ("anchor_plan.hpp", plan),
    ]:
        (path / f).write_bytes(text.encode())


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
