"""Instrument only the newly generated Anchor headers, with single-match guards."""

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
    int retry{},compact{},compensated{};
    double caution{},drift_mm{},tilt_rad{},hazard{};""",
    )
    plan = replace(
        plan, "if(info.prepared){", "if(info.compact){} else if(info.prepared){"
    )
    plan = replace(
        plan,
        "other_trace.prepared=mode.prepared;",
        "other_trace.prepared=mode.prepared; other_trace.compact=tr.compact;",
    )
    # Preserve the full, non-placement reference. Penalize an abrupt braking
    # reversal in the near landing interval and a large residual ankle shift.
    plan = replace(
        plan,
        "for(int i=0;i<6;i++)cost+=",
        """if(placement && info.caution>0.){
            const double settle=dot(forward,response.at(center+.120));
            const double pull=std::max(0.,dx-leave-.002);
            cost+=info.caution*(.90*pull*pull+.48*settle*settle+.34*dx*dx);
        }
        for(int i=0;i<6;i++)cost+=""",
    )
    control = replace(
        control,
        '#include "anchor_plan.hpp"',
        '''#include "anchor_plan.hpp"
#include "landing.hpp"
#include "inverse.hpp"
#include "admission.hpp"''',
    )
    control = replace(
        control,
        "const bool dual_,orient_,queue_;",
        """landing::Forecast forecast_;
    landing::Drive inverse_;
    const bool recover_, risk_, use_inverse_, dual_,orient_,queue_;""",
    )
    control = replace(
        control,
        'dual_(mode_=="confirm"',
        '''recover_(mode_=="rescue" || mode_=="balance" || mode_=="drive" || mode_=="landing"),
        risk_(mode_=="balance" || mode_=="landing"),
        use_inverse_(mode_=="drive" || mode_=="landing"),
        dual_(recover_ || mode_=="lite" || mode_=="gate" || mode_=="confirm"''',
    )
    control = replace(
        control, "lag_.reset();", "forecast_.reset(); inverse_.reset(); lag_.reset();"
    )
    control = replace(
        control,
        "if(old(mode_))return e;",
        """forecast_.step(x);
        if(e.adaptive.hit>=0){
            const double r=landing::caution(forecast_,e.adaptive.eta_ms,e.drift_mm,e.tilt_rad,e.hazard);
            if(risk_)e.caution=r;
        }
        if(old(mode_))return e;""",
    )
    control = replace(
        control,
        "if(g==anchor::Gate::ready)opt.prepared=&seed_.path;",
        """if(g==anchor::Gate::ready){
                if(mode_=="lite")e.compact=1;
                else if(!recover_ && mode_!="gate")opt.prepared=&seed_.path;
            }
            else if(recover_ && landing::recover(x,hit.hit,hit.eta_ms,safe_bus,allowed,g==anchor::Gate::absent)){
                e.retry=1;
            }""",
    )
    control = replace(
        control,
        "const auto tau=drive_.step(",
        """e.compensated=use_inverse_ && allowed && m.stage;
        const auto tau=use_inverse_ ?
            inverse_.step(x,cfg,e.actuator,m.q,m.dq,m.ddq,allowed && m.stage,planner_.path(),m.rise_ms,m.millis)
            : drive_.step(""",
    )
    fields = "retry compact compensated caution drift_mm tilt_rad hazard".split()
    io = replace(io, "prep_mm,prime_eta", "prep_mm,prime_eta," + ",".join(fields))
    io = replace(
        io,
        " << e.prime_eta <<",
        " << e.prime_eta" + "".join(" << ',' << e." + name for name in fields) + " <<",
    )
    for f, text in [
        ("control.hpp", io),
        ("control_reach.hpp", control),
        ("anchor_plan.hpp", plan),
    ]:
        (path / f).write_bytes(text.encode())


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
