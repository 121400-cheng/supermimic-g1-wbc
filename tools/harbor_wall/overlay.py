"""Only the isolated expiry build receives these two diagnostic arms."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.pact_rt.overlay import change  # noqa: E402


def split(out):
    def patch(name, *edits):
        file = out / name
        s = file.read_text()
        for old, new in edits:
            s = change(s, old, new)
        file.write_bytes(s.encode())

    def routes(name, token, count):
        file = out / name
        s = file.read_text()
        if s.count(token) != count:
            raise ValueError("Changed receiver routing")
        options = [
            token.replace("hexpire", a) for a in ("hexpire", "hlegoff", "hwaistoff")
        ]
        file.write_bytes(s.replace(token, "(" + " || ".join(options) + ")").encode())

    routes("main.cpp", 'opt.response.starts_with("hexpire@")', 1)
    routes("guarded.hpp", 's=="hexpire"', 2)
    routes("control_reach.hpp", 'mode_=="hexpire"', 1)
    patch(
        "control_reach.hpp",
        (
            "window_.step(mode_,tick,",
            'window_.step((mode_=="hlegoff" || mode_=="hwaistoff")?"hexpire":mode_,tick,',
        ),
        ("stance_.apply(s,out,cfg,x,e)", "stance_.apply(s,out,cfg,x,e,mode_)"),
        (
            "void apply(const State& s,Command& out,const Config& cfg,const Packet& x,Effect& e) {",
            "void apply(const State& s,Command& out,const Config& cfg,const Packet& x,Effect& e,std::string_view mode) {",
        ),
        (
            "const double gain=original*e.h.hScale;",
            """const double gain=original*e.h.hScale;
        const double legGain=mode=="hlegoff"?original:gain;
        const double waistGain=mode=="hwaistoff"?original:gain;""",
        ),
        ("requested*gain", "requested*(k<12?legGain:waistGain)"),
        ("e.support=1000.*gain*", "e.support=1000.*legGain*"),
        (
            "(e.stance>0. || e.waist>0.)",
            '((mode!="hlegoff" && e.stance>0.) || (mode!="hwaistoff" && e.waist>0.))',
        ),
    )


if __name__ == "__main__":
    split(Path(sys.argv[1]))
