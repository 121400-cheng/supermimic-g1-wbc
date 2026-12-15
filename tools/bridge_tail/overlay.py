"""One additional planner treatment. Keep prior experimental modes unchanged."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.pact_rt.overlay import change  # noqa: E402


def generate(out):
    main = out / "main.cpp"
    mark = 'opt.response.starts_with("brtrim@")'
    main.write_bytes(
        change(
            main.read_text(), mark, 'opt.response.starts_with("brtail@") || ' + mark
        ).encode()
    )
    h = out / "guarded.hpp"
    body = '#include "../bridge_tail/tail.hpp"\n' + h.read_text()
    body = change(
        body,
        "const bridge::Mode mode;",
        "const bool conditional; const bridge::Mode mode;",
    )
    body = change(
        body,
        "mode(bridge::mode(s))",
        'conditional(s=="brtail"),mode(conditional?bridge::Mode::trim:bridge::mode(s))',
    )
    body = change(
        body,
        "request=bridge::choose(",
        "request=conditional?bridge::conditional(historyAtSend):bridge::choose(",
    )
    h.write_bytes(body.encode())


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
