"""Separate build to validate the exploratory weak-support treatment."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.confluence_rt.overlay import generate  # noqa: E402
from tools.pact_rt.overlay import change  # noqa: E402


def guard(out):
    generate(out, True)
    main = out / "main.cpp"
    flag = 'opt.response.starts_with("cfzero@")'
    main.write_bytes(
        change(
            main.read_text(), flag, 'opt.response.starts_with("cfguard@") || ' + flag
        ).encode()
    )
    h = out / "guarded.hpp"
    s = h.read_text()
    for mark, replacement in [
        ("    Audit audit{};", "    Audit audit{};bool guard{};"),
        (
            "const confluence::Mode strategy;bool first",
            "const bool gated;const confluence::Mode strategy;bool first",
        ),
        (
            "strategy(confluence::mode(s)),",
            'gated(s=="cfguard"),strategy(gated?confluence::Mode::zero:confluence::mode(s)),',
        ),
        ("job.strategy=strategy;", "job.strategy=strategy;job.guard=gated;"),
        (
            "const bool use=forced ||",
            """const bool pass=audit.reference.valid && audit.alternate.valid &&
                audit.reference.support<.35 && audit.reference.duty<.50 &&
                audit.decision.average < -1.5 && audit.decision.clearLoss<=.10 &&
                audit.decision.supportLoss<=0.;
            const bool use=guard?pass:forced ||""",
        ),
    ]:
        s = change(s, mark, replacement)
    h.write_bytes(s.encode())


if __name__ == "__main__":
    guard(Path(sys.argv[1]))
