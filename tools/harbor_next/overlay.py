"""Patch only the Linux SIL runner generated in the isolated build."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def substitute(s, a, b):
    if s.count(a) != 1:
        raise ValueError("Unexpected upstream code: " + a)
    return s.replace(a, b)


def generate(out):
    # Fork before the earliest grant, never suppress the second plan.
    header = (HERE.parent / "harbor_fork/branch.hpp").read_text()
    header = substitute(header, "edge = 2044", "edge = 900")
    old = header[header.index("inline bool withhold(") : header.index("struct Output")]
    if "sent != 2041" not in old:
        raise ValueError("Unknown split code")
    header = substitute(
        header,
        old,
        """
inline bool withhold(std::uint64_t, std::uint64_t) { return false; }
inline bool first_window(std::uint64_t tick) {
    return shadow && tick>=edge && tick<1000;
}
inline std::string_view probe;
""",
    )
    header = substitute(
        header,
        'shadow = choice == "shadow";',
        """shadow = choice == "shadow";
        if (shadow) {
            const char* value = std::getenv("HARBOR_PROBE");
            if (!value) throw std::logic_error("No intervention specified");
            probe = value;
            if (probe!="half" && probe!="fast")
                throw std::logic_error("Unknown intervention");
        }""",
    )
    header = substitute(header, "shadow,skip,nstate", "shadow,changed,nstate")
    (out / "branch.hpp").write_bytes(header.encode())
    file = out / "main.cpp"
    s = substitute(
        file.read_text(),
        "opt.seed!=966326",
        "(opt.seed!=966326 && opt.seed!=983211 && opt.seed!=367425)",
    )
    s = substitute(
        s, "(split_sil::suppressed && k==split_sil::edge)", "split_sil::suppressed"
    )
    file.write_bytes(s.encode())
    # A modifies the output deviation only. B advances the original cubic
    # return by a second step on the same withdrawal event, with no new vote.
    file = out / "handoff.hpp"
    s = file.read_text()
    site = 'h.hScale=taper_.advance(p,mode!="hwatch" && m.stage,mode,true);'
    s = substitute(
        s,
        site,
        site
        + """
        if (split_sil::first_window(tick) && h.hScale<1.) {
            if(split_sil::probe=="half") {
                h.hScale=1.-(1.-h.hScale)*.5;
                split_sil::suppressed=true;
            } else if (taper_.withdrawn) {
                h.hScale=taper_.advance(p,mode!="hwatch" && m.stage,mode,true);
                split_sil::suppressed=true;
            }
        }""",
    )
    file.write_bytes(s.encode())


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
