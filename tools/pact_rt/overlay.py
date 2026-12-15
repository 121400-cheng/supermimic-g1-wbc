"""Compose a Pact-only experiment in the isolated native simulation build."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = "txActive txVeto newRx wrenchOn riskOn projected wrenchVeto heightVeto penalized maxResidual refLift pelvisLift footLift loadRatio normalDelta supportProb capture riskCharge refFore refExt refRoll refPitch shadowLift shadowForce shadowRatio shadowValid".split()


def change(code, mark, new):
    if code.count(mark) != 1:
        raise ValueError(mark)
    return code.replace(mark, new)


def generate(out):
    def read(k):
        return (out / k).read_text()

    main = read("main.cpp")
    main = change(
        main,
        "  MuJoCoBackend plant(argv[1], meta);",
        """  if(opt.response.starts_with("strata@") || opt.response.starts_with("duplex@") || opt.response.starts_with("contact@") || opt.response.starts_with("cautious@") ||
      opt.response.starts_with("fusion@") || opt.response.starts_with("pact@"))
    pact::robot.load(argv[1],meta);
  MuJoCoBackend plant(argv[1], meta);""",
    )
    p = read("anchor_plan.hpp")
    p = change(
        p,
        '#include "response.hpp"',
        '#include "response.hpp"\n#include "contact.hpp"\n#include "risk.hpp"',
    )
    p = change(
        p,
        "double mix{},uncertain{};",
        """double mix{},uncertain{};
    const std::array<float,29> *angles{},*pGain{},*dGain{};
    std::array<float,12> authorizedFF{};
    int txActive{},txVeto{},newRx{},wrenchOn{},riskOn{},projected{},wrenchVeto{},heightVeto{},penalized{};
    double maxResidual{},refLift{},pelvisLift{},footLift{},loadRatio{},normalDelta{},supportProb{},capture{},riskCharge{},refFore{},refExt{},refRoll{},refPitch{},shadowLift{},shadowForce{},shadowRatio{},shadowValid{};""",
    )
    p = change(
        p,
        "double lowest=1.e9;",
        """double lowest=1.e9,baseUse=0.;
    pact::Linearization linear;
    const bool dynamic=tr.wrenchOn && tr.angles && tr.pGain && tr.dGain &&
        linear.prepare(*tr.angles,*tr.pGain,*tr.dGain,side,-x[39],-x[40],-x[41]);
    std::array<double,12> contactZ{};
    pact::Estimate referenceRisk{};""",
    )
    p = change(
        p,
        "double pen=0.,minZ=1.;",
        "std::array<double,12> predicted{}; double pen=0.,minZ=1.;",
    )
    p = change(
        p,
        "if(!variant)reference[i]=zmin;",
        "predicted[i]=zmin;if(!variant)reference[i]=zmin;",
    )
    p = change(
        p,
        "        if(cost+1.e-10>=lowest)return;\n        lowest=cost;",
        (HERE / "evaluate.inc").read_text(),
    )
    p = change(
        p,
        "        evaluate(y,r,sr,plus,roll1,pitch1,offset+3);",
        """        evaluate(y,r,sr,plus,roll1,pitch1,offset+3);
        if(dynamic){
            // Test co-contraction relief, earlier load and a neutral trunk.
            // The same old clearance checks apply to these alternatives.
            evaluate(initial.path,r,r,.40*neutral,.5*roll0,.5*pitch0,40+offset);
            evaluate(y,r,r,neutral,0.,0.,41+offset);
            evaluate(y,r,sr,.75*neutral,roll0,pitch0,42+offset);
        }""",
    )
    p = change(
        p,
        "    if(tr.variant){",
        """    // Common-state diagnostic, evaluated only AFTER the decision. Never feeds back.
    if(pact::robot.model() && tr.angles && (dynamic ||
       (!tr.wrenchOn && linear.prepare(*tr.angles,*tr.pGain,*tr.dGain,side,-x[39],-x[40],-x[41])))){
        const Response finalMotor(q[3],bus,best.rise,best.path);
        const auto test=linear.solve(finalMotor,bus,.001*tr.stance_rise,tr.extension,tr.rot_r,tr.rot_p,load);
        tr.shadowLift=1000.*std::clamp((load-.35)/.55,0.,1.)*test.at(test.pelvis,center);
        tr.shadowForce=test.force;tr.shadowRatio=test.utilization;tr.shadowValid=1.;
    }
    if(tr.variant){""",
    )
    c = read("control_reach.hpp")
    c = change(c, '#include "adapt.hpp"', '#include "adapt.hpp"\n#include "link.hpp"')
    c = change(
        c,
        "const bool extra_,adapt_,rx_;",
        "pact::Sender sender_;\n    const bool whole_,safe_,tx_,newRx_,parent_,extra_,adapt_,rx_;",
    )
    c = change(
        c,
        'extra_(mode_=="phase"',
        '''whole_(mode_=="contact" || mode_=="cautious" || mode_=="fusion" || mode_=="pact"),
        safe_(mode_=="cautious" || mode_=="pact"),
        tx_(mode_=="send" || mode_=="duplex" || mode_=="fusion" || mode_=="pact"),
        newRx_(mode_=="listen" || mode_=="duplex" || mode_=="fusion" || mode_=="pact"),
        parent_(whole_ || tx_ || newRx_),
        extra_(parent_ || mode_=="phase"''',
    )
    c = change(c, "adapt_(mode_", "adapt_(parent_ || mode_")
    c = change(c, "rx_(mode_", "rx_(parent_ || mode_")
    c = change(c, '? 1 : (mode_=="body"', '? 1 : (parent_ || mode_=="body"')
    c = change(c, "base_.reset();", "sender_.reset();base_.reset();")
    c = change(
        c,
        "e.use_rx=rx_;",
        """e.use_rx=rx_;
        e.angles=&s.q;e.pGain=&cfg.kp;e.dGain=&cfg.kd;
        e.wrenchOn=whole_;e.riskOn=safe_ && choice_.number==0;e.newRx=newRx_;""",
    )
    c = change(
        c,
        "        if(flags_.coordinate",
        (HERE / "send.inc").read_text() + "        if(flags_.coordinate",
    )
    io = read("control.hpp")
    io = change(
        io, "receiver_.reset();slots_", "peer_.reset();receiver_.reset();slots_"
    )
    io = change(
        io,
        "strata::Receiver receiver_;",
        "strata::Receiver receiver_;pact::Receiver peer_;",
    )
    io = change(
        io,
        "bool enabled{};\n        std::array<float,12> bias{};",
        "bool enabled{};\n        std::array<float,12> bias{}; bool peer{};",
    )
    io = change(
        io,
        "out.policy_seq!=0,e.increment};",
        """out.policy_seq!=0,e.increment,bool(e.newRx)};""",
    )
    io = change(
        io,
        ",use_rx,send_h",
        ",use_rx," + ",".join(FIELDS) + ",raw_h,raw_k,raw_a,send_h",
    )
    io = change(
        io,
        " << e.use_rx;",
        " << e.use_rx"
        + "".join(" << ',' << e." + k for k in FIELDS)
        + ";\n        for(int j:{0,3,4}) log_ << ',' << (e.plan.stage?e.authorizedFF[6*e.plan.side+j]:0.f);",
    )
    io = change(
        io,
        "const auto next=receiver_.step(",
        """if(!active){peer_.reset();receiver_.reset();}
        const auto next=p.peer?peer_.step(p.bias,ff,p.side,p.elapsed,p.rise,age,fresh,active):receiver_.step(""",
    )
    io = change(
        io,
        "receiver_.commit(actual);",
        "if(p.peer)peer_.commit(actual);else receiver_.commit(actual);",
    )
    for name, data in [
        ("main.cpp", main),
        ("control.hpp", io),
        ("control_reach.hpp", c),
        ("anchor_plan.hpp", p),
    ]:
        (out / name).write_bytes(data.encode())


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
