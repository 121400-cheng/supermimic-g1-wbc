"""Apply only to a temporary, isolated Harbor contact build."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tools.harbor_contact import overlay as parent  # noqa: E402
from tools.pact_rt.overlay import change  # noqa: E402


def generate(out):
    parent.generate(out)
    source = (parent.HERE / "feedback.hpp").read_text()
    begin = source.index("// A confirmed prospective")
    end = source.index("class Window", begin)
    source = source[:begin] + source[end:]
    for mark, repl in [
        ("namespace harbor {", '#include "grant.hpp"\nnamespace harbor {'),
        ("Taper taper_{};", "handoff::Transfer taper_{};"),
        (
            'taper_.advance(0.,mode!="hwatch")',
            'taper_.advance(0.,mode!="hwatch",mode,false)',
        ),
        (
            'taper_.advance(p,mode!="hwatch" && m.stage)',
            'taper_.advance(p,mode!="hwatch" && m.stage,mode,true)',
        ),
    ]:
        source = change(source, mark, repl)
    (out / "handoff.hpp").write_bytes(source.encode())

    def edit(filename, edits):
        f = out / filename
        s = f.read_text()
        for before, after in edits:
            s = change(s, before, after)
        f.write_bytes(s.encode())

    edit(
        "control_reach.hpp",
        [
            ('"../harbor_contact/feedback.hpp"', '"handoff.hpp"'),
            (
                'mode_=="hblend"',
                '(mode_=="hblend" || mode_=="hpersist" || mode_=="hwait")',
            ),
        ],
    )
    edit(
        "main.cpp",
        [
            (
                'opt.response.starts_with("hblend@")',
                'opt.response.starts_with("hblend@") || opt.response.starts_with("hpersist@") || opt.response.starts_with("hwait@")',
            )
        ],
    )
    # Both enabled and nominal must inherit Pulse's receiver path.
    guard = out / "guarded.hpp"
    token = 's=="hwatch"'
    if guard.read_text().count(token) != 2:
        raise ValueError("Unexpected receiver routing")
    guard.write_bytes(
        guard.read_text()
        .replace(token, 's=="hpersist" || s=="hwait" || ' + token)
        .encode()
    )
    # Observe the actual synchronous solve duration, without changing
    # the logical age, scheduler or adoption rules of the fixed replay.
    edit(
        "guarded.hpp",
        [("if(live)log.solveUs=job->micros;", "log.solveUs=job->micros;")],
    )


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
