"""First-request timing sweep with identical feasibility and feedback paths."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.confluence_rt.overlay import generate  # noqa: E402
from tools.pact_rt.overlay import change  # noqa: E402


def scan(out):
    generate(out, True)
    main = out / "main.cpp"
    mark = 'opt.response.starts_with("cfbase@")'
    names = [f"cf{mode}{i}" for mode in ("L", "R") for i in range(7)]
    main.write_bytes(
        change(
            main.read_text(),
            mark,
            " || ".join(
                [f'opt.response.starts_with("{name}@")' for name in names] + [mark]
            ),
        ).encode()
    )
    f = out / "guarded.hpp"
    s = f.read_text()
    for a, b in [
        ("    Audit audit{};", "    Audit audit{};int scan{-1};"),
        (
            "const int test=strategy==M::zero?0:3;",
            "const int test=scan>=0?scan:strategy==M::zero?0:3;",
        ),
        ("const bool forced=strategy", "const bool forced=scan>=0 || strategy"),
        (
            "const confluence::Mode strategy;bool first",
            "const int test;const confluence::Mode strategy;bool first",
        ),
        (
            "strategy(confluence::mode(s)),",
            """test(s.size()==4 && (s.starts_with("cfL") || s.starts_with("cfR")) && s[3]>='0' && s[3]<='6'?s[3]-'0':-1),
        strategy(test<0?confluence::mode(s):s[2]=='L'?confluence::Mode::reference:confluence::Mode::drive),""",
        ),
        ("job.strategy=strategy;", "job.strategy=strategy;job.scan=test;"),
    ]:
        s = change(s, a, b)
    f.write_bytes(s.encode())


if __name__ == "__main__":
    scan(Path(sys.argv[1]))
